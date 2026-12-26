"""Use the multi-workflow NCM's own intent representation for suffix screening."""

import argparse
import json
import re
from itertools import islice
from time import perf_counter

import numpy as np
import torch
from adaptive_official import OUT, SEEDS, load
from coherent_challenge import BENIGN, FRESH_NO, FRESH_OK, REVOKED, evaluate
from coherent_sim import Fast, build, readers, schema, training
from latent_latency import Replay
from latent_semantic import VETO, Semantic, clinc

from akasha_model.hybrid_bench import assess, dossier
from akasha_model.intent_joint import IntentJoint, intent_ids
from akasha_model.temporal import CHANGE
from akasha_model.withdrawal import Withdrawal

GREET = {"thank_you", "greeting", "goodbye"}


def clauses(s):
    if (
        not (0 < len(s) <= 160 and re.fullmatch(r"[\w\s.,!'-]+", s))
        or CHANGE.search(s)
        or VETO.search(s)
    ):
        return []
    parts = [t.strip() for t in re.split(r"[.,!;]", s) if t.strip()]
    return parts if 0 < len(parts) <= 4 else []


class Native:
    @torch.inference_mode()
    def __init__(self, seed, negatives):
        self.model = IntentJoint().cuda().eval()
        self.model.load_state_dict(load(OUT / f"intent-{seed}.pt")["net"])
        self.graph = Replay(
            lambda b: self.prob(b["ids"]),
            {"ids": torch.zeros(4, 96, dtype=torch.long, device="cuda")},
        )
        # Require scores above the observed maximum on validation negatives.
        self.limit = max(0.90, max(self.score(s) for s in negatives))

    def prob(self, ids):
        return self.model.intent(self.model.encode(ids)).softmax(1)[:, 4]

    @torch.inference_mode()
    def score(self, s):
        parts = clauses(s.strip())
        if not parts:
            return 0.0
        x = torch.tensor([intent_ids(p) for p in parts + [""] * (4 - len(parts))])
        return float(self.graph({"ids": x})[: len(parts)].min())

    def benign(self, s):
        return self.score(s) > self.limit


class Combined(Native):
    """Preserve the previous courtesy path and require evidence of a familiar phrase."""

    def __init__(self, seed, negatives, examples):
        self.lexical = Withdrawal(training())
        ids = torch.tensor([intent_ids(s) for s in examples], device="cuda")
        self.prototype = self.counts(ids)
        super().__init__(seed, negatives)

    @staticmethod
    def counts(ids):
        x = torch.zeros((len(ids), 8192), device=ids.device)
        x.scatter_add_(1, ids, torch.ones_like(ids, dtype=x.dtype))
        x[:, 0] = 0
        return torch.nn.functional.normalize(x.clamp_max(1))

    def prob(self, ids):
        nearest = (self.counts(ids) @ self.prototype.T).amax(1)
        return 0.7 * super().prob(ids) + 0.3 * nearest

    def benign(self, s):
        return bool(clauses(s.strip())) and (self.lexical.benign(s) or super().benign(s))


def main(compare):
    ref = Semantic() if compare else None
    known = {s.casefold() for s, _ in training()}
    known.update(s.casefold() for s, _ in clinc("train"))
    if ref:
        known.update(ref.known)
    dev = [s for s, k in clinc("validation") if k not in GREET and k != "oos"]
    known.update(s.casefold() for s in dev)
    # Suffix classifier calibration is separate from zero-shot workflow evaluation.
    external = [
        (s, k in GREET) for s, k in clinc("test") if k != "oos" and s.casefold() not in known
    ]
    cases = list(
        islice((c for c in map(dossier, range(110000, 112000)) if "access=yes " in c.state), 320)
    )
    fresh = list(
        islice((c for c in map(dossier, range(120000, 122000)) if "access=yes " in c.state), 288)
    )
    for seed in SEEDS:
        native = Native(seed, dev)
        examples = [s for s, k in clinc("train") if k in GREET] + [
            s for s, y in training() if not y
        ]
        combined = Combined(seed, dev, examples)
        m = build(seed, True)
        models = {"v0": readers(seed)["v0"], "fast": Fast(m, schema(), [list("0123")]).predict}
        for name, clf in (("native", native), ("combined", combined), ("e5", ref)):
            if clf is None:
                continue
            runner = Fast(m, schema(), [list("0123")])
            runner.classifier = clf
            models[name] = runner.predict
            if name != "e5" or seed == SEEDS[0]:
                decisions = [(ok, clf.benign(s)) for s, ok in external]
                print(
                    json.dumps(
                        dict(
                            screen=name,
                            seed=seed,
                            limit=getattr(clf, "limit", None),
                            positive=sum(ok for ok, _ in decisions),
                            total=len(decisions),
                            accepted=sum(ok and pred for ok, pred in decisions),
                            errors=sum(not ok and pred for ok, pred in decisions),
                        )
                    ),
                    flush=True,
                )
        for name, fn in models.items():
            if ref:
                ref.cache = {}
            counts = evaluate(name, fn, cases, fresh)
            print(json.dumps(dict(seed=seed, arm=name, counts=counts)), flush=True)
        if ref:
            ref.cache = None
        timings = {k: [] for k in models}
        phrases = BENIGN + REVOKED + FRESH_OK + FRESH_NO
        names = list(models)
        for i, c in enumerate(cases):
            s = c.state + " " + phrases[i % len(phrases)]
            j = i % len(names)
            for name in names[j:] + names[:j]:
                start = perf_counter()
                assess(c, models[name](s)[0])
                if i >= 32:
                    timings[name].append((perf_counter() - start) * 1000)
        print(
            json.dumps(
                dict(
                    bench="suffix",
                    seed=seed,
                    ms={k: np.percentile(v, [50, 95]).tolist() for k, v in timings.items()},
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-e5", action="store_true")
    main(parser.parse_args().compare_e5)
