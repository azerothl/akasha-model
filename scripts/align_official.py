"""Frozen comparison of aligned trajectory decoders, business evidence and early selection."""

import json
import sys
from functools import partial
from pathlib import Path
from statistics import mean

import torch
from adaptive_official import SEEDS
from align_cases import generate
from align_fit import KINDS, PARENTS, ROOT, Candidate, Parent
from coadapt_official import frozen_policy, policy, profile, report
from history_fit import segments
from history_official import batches
from jointcast_report import records
from latent_latency import Replay
from relay_official import inputs, replay, service
from repair_official import qualify
from stream_official import paired_intervals

from akasha_model.history_fusion import pack_trigrams
from akasha_model.ledger import FOCUS, WIDTH, features, learn
from akasha_model.turns import Provenance, Speaker, indices

EXTRA = tuple(f"{p}_{mode}" for p in ("large", "small") for mode in ("facts", "mix"))
NATIVE = (*PARENTS, *KINDS, *EXTRA)
ARMS = ("v0", "plain", "fix", *NATIVE)
LARGE = ("fix", *(k for k in NATIVE if k.startswith("large")))
PAIRS = (
    *((k, "v0") for k in ARMS[1:]),
    *((k, k.split("_")[0] + "_joint") for k in (*KINDS, *EXTRA)),
    *(
        (f"{p}_{a}", f"{p}_{b}")
        for p in ("large", "small")
        for a, b in (("map", "more"), ("facts", "map"), ("mix", "facts"))
    ),
)
TAGS = {k: "pattern_" + k for k in NATIVE}


class Business:
    def __init__(self, parent, readouts):
        self.parent = parent
        self.needs_prior = parent.needs_prior
        self.readouts = readouts

    def __call__(self, *args):
        return self.parent(*args)

    def adjust(self, task, scores, x):
        if task not in self.readouts:
            return scores
        return 0.65 * scores + 0.75 * (x @ self.readouts[task])


def train_readouts(rows, ds):
    synthetic = list(generate(rows, "train", 1200))
    speaker = Speaker.fit(
        [
            (indices(m["text"]), m["role"] == "customer")
            for r in rows
            for m in r["context"].get("thread", ())
            if m.get("role") in ("customer", "agent")
        ]
    )
    result = {"speaker": torch.from_numpy(speaker.weights), "mix": {}, "facts": {}}
    for task in FOCUS:
        subset = [r for r in rows if r["workflow"] == task]
        extra = [r for r in synthetic if r["workflow"] == task]
        options = ds[task].options.cpu().numpy()
        for mode, aux in (("facts", ()), ("mix", extra)):
            result[mode][task] = learn(subset, options, aux)
    torch.save(result, ROOT / "readouts.pt")


def base_inputs(row):
    # The existing single-case collator expects supervision. Always use
    # placeholders and discard them before inference, including on raw input.
    qs = []
    for q in row["questions"]:
        size = len(q.get("options", q.get("levels", [0, 1])))
        qs.append(dict(q, label=0, target=[1.0] + [0.0] * (size - 1)))
    row = dict(row, questions=qs)
    _, batch = next(batches([row], (torch.empty(0), torch.empty(0))))
    return {k: v for k, v in batch.items() if k not in ("vec", "grams")}


class Prepare:
    def __init__(self, selector, *, raw=False):
        self.selector = selector
        self.raw = raw
        self.page = torch.empty(1, WIDTH, pin_memory=True)
        self.view = self.page[0].numpy()
        self.gpu = torch.empty_like(self.page, device="cuda")

    def __call__(self, svc, name, row, b, live):
        selected = self.selector.filter(row) if self.selector else row
        large = name in LARGE or name == "v0"
        if large and (self.raw or selected is not row):
            b = base_inputs(selected)
        if name == "v0":
            return b
        if live or self.raw or selected is not row:
            pack_trigrams(segments(selected), svc.view)
            b = dict(b, grams=svc.ids.copy_(svc.page, non_blocking=True))
        if name in EXTRA:
            self.view[:] = features(selected["context"])
            b = dict(b, business=self.gpu.copy_(self.page, non_blocking=True))
        return b


def build(seed, ds, samples):
    ranker, public, _ = frozen_policy(seed)
    state = torch.load(ROOT / "readouts.pt", map_location="cpu", weights_only=True)
    local = Speaker(state.pop("speaker").numpy())
    candidates = {k: Parent(seed, k, ds) for k in PARENTS}
    candidates.update({k: Candidate(seed, k, ds) for k in KINDS})
    for name in EXTRA:
        base, kind = name.split("_")
        candidates[name] = Business(
            candidates[base + "_map"], {k: v.cuda() for k, v in state[kind].items()}
        )
    svc = service(seed, ds, samples, base=ARMS, arms=ARMS, candidates=candidates)
    svc.preprocessors = dict.fromkeys(PARENTS, Provenance(ranker, public).filter)
    svc.selector = Provenance(ranker, local)
    svc.preparers = dict.fromkeys((*KINDS, *EXTRA), Prepare(svc.selector))
    for task in ds:
        sample = next(b["native"] for row, _, b in samples if row["workflow"] == task)
        for k in EXTRA:
            fn, _ = svc.calls[task, k]
            payload = dict(sample, business=torch.zeros(1, WIDTH, device="cuda"))
            svc.calls[task, k] = fn, Replay(fn, payload)
    return svc


def load_policy(seed):
    return json.loads((ROOT / f"policy-{seed}.json").read_text(encoding="utf8"))


@torch.no_grad()
def main(folder, frozen):
    parts, ds, items = inputs(folder)
    if not frozen:
        train_readouts(parts["train"], ds)
    paired = {k: [] for k in ARMS}
    for seed in SEEDS:
        svc = build(seed, ds, items["test"])
        if frozen:
            replay(seed, svc, items, parts, load_policy(seed), restore_policy=policy)
        else:
            state = qualify(
                seed,
                svc,
                items,
                parts,
                paired,
                cascade=False,
                extra_policy=partial(profile, pattern_arms=NATIVE),
                large_arms=LARGE,
            )
            (ROOT / f"policy-{seed}.json").write_text(json.dumps(state), encoding="utf8")
        del svc
    if not frozen:
        paired_intervals(paired, PAIRS, ds, parts["test"])


def diagnostics(official, first, second):
    stats = report(official, first, second, arms=ARMS, tags=TAGS)
    for name, row in stats.items():
        key = TAGS.get(name, "adapt_fix" if name == "fix" else name)
        measured = [r for r in official if r.get("arm") == key]
        # The test base rate is a retrospective reference only. The original
        # promotion checks use the absolute Brier and never read this diagnostic.
        constant = mean((r["hits"] / 400) * (1 - r["hits"] / 400) for r in measured)
        row["constant_brier"] = constant
        row["brier_skill"] = 1 - row["brier"] / constant if constant > 0 else None
        row["field_brier"] = mean(r["field_cal"] for r in measured)
    return stats


if __name__ == "__main__":
    if "--report" in sys.argv:
        rows = [records(ROOT / f"{stem}.txt") for stem in ("official", "replay", "repeat")]
        print(json.dumps(diagnostics(*rows), indent=2))
    else:
        main(Path(sys.argv[1]), "--replay" in sys.argv[2:])
