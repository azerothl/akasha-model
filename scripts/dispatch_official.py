"""Frozen comparison and replay of single-branch dispatch on the official typed split."""

import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from adaptive_official import SEEDS
from align_official import Business, base_inputs
from align_official import Prepare as Legacy
from coadapt_official import frozen_policy, policy, profile, report
from dispatch_fit import NEW, PARENTS, ROOT, SOURCE, Candidate, Depth, pack
from history_fit import segments
from jointcast_report import records
from latent_latency import Replay
from relay_official import inputs, labels, replay, service
from repair_official import qualify
from stream_official import calibration_inputs, paired_intervals

from akasha_model.dialogue import Dialogue
from akasha_model.dispatch import facts, select
from akasha_model.history_fusion import pack_trigrams
from akasha_model.ledger import FOCUS, WIDTH, features
from akasha_model.turns import Provenance, Speaker

ARMS = ("v0", "plain", *PARENTS, *NEW)
TAGS = {k: "pattern_" + k for k in ARMS[2:]}
PAIRS = (
    *((k, "v0") for k in ARMS[1:]),
    *((k, p) for k in NEW for p in PARENTS),
    ("dynamic", "routed"),
    ("dynamic", "head_small"),
    ("dynamic", "head_large"),
    ("routed", "head_large"),
)


class Prepare(Legacy):
    def __init__(self, seed, rows, speaker, ranker):
        super().__init__(Provenance(ranker, speaker))
        self.dialogue = Dialogue.fit(speaker, rows)
        data = json.loads((ROOT / f"dispatch-{seed}.json").read_text(encoding="utf8"))
        self.params = {t: {k: np.asarray(w) for k, w in v.items()} for t, v in data.items()}

    def __call__(self, svc, name, row, b, live):
        task = row["workflow"]
        old = name in PARENTS
        selected = (
            self.selector.filter(row) if old else self.dialogue.filter(row, self.selector.editions)
        )
        x = features(selected["context"]) if old else facts(selected)
        a = select(task, x, self.params[task], name)
        if task in FOCUS:
            self.view[:] = x
            business = self.gpu.copy_(self.page, non_blocking=True)
            if a == "head":
                return a, dict(business=business)
        if a.startswith("large") and (self.raw or selected is not row):
            b = base_inputs(selected)
        if live or self.raw or selected is not row:
            pack_trigrams(segments(selected), svc.view)
            b = dict(b, grams=svc.ids.copy_(svc.page, non_blocking=True))
        if task in FOCUS:
            b = dict(b, business=business)
        return a, b


def build(seed, ds, samples, train):
    ranker, _, _ = frozen_policy(seed)
    state = torch.load(SOURCE / "readouts.pt", map_location="cuda", weights_only=True)
    speaker = Speaker(state["speaker"].cpu().numpy())
    parents = {k: Candidate(seed, k + "_map", ds) for k in ("large", "small")}
    graphs = {
        k + str(h): Business(Depth(p, h), state["mix"])
        for k, p in parents.items()
        for h in range(4)
    }
    svc = service(seed, ds, samples, base=("v0", "plain", *graphs), arms=ARMS, candidates=graphs)
    svc.preparers = dict.fromkeys(ARMS[2:], Prepare(seed, train, speaker, ranker))
    for task, d in ds.items():
        sample = next(b["native"] for row, _, b in samples if row["workflow"] == task)
        extra = {}
        if task in FOCUS:
            extra = dict(business=torch.zeros(1, WIDTH, device="cuda"))

            def head(b, w=state["mix"][task], options=d.options):
                return pack(b["business"] @ w, options)

            svc.calls[task, "head"] = head, Replay(head, extra)
        for k in graphs:
            fn, _ = svc.calls[task, k]
            payload = sample if k.startswith("large") else dict(grams=sample["grams"])
            svc.calls[task, k] = fn, Replay(fn, dict(payload, **extra))
    return svc


def load_policy(seed):
    return json.loads((ROOT / f"policy-{seed}.json").read_text(encoding="utf8"))


def calibrate(seed, train, ds):
    held = torch.load(ROOT / f"held-{seed}.pt", map_location="cpu", weights_only=True)
    y, domain = labels(train, ds)

    def fit(seed, k, proxy, data, measure, baseline):
        if k in NEW:
            out = held[k].numpy()
            proxy = (*calibration_inputs(out), domain, out[:, :5] == y)
        return profile(seed, k, proxy, data, measure, baseline, pattern_arms=ARMS[2:])

    return fit


@torch.no_grad()
def main(folder, frozen):
    parts, ds, items = inputs(folder)
    paired = {k: [] for k in ARMS}
    for seed in SEEDS:
        svc = build(seed, ds, items["test"], parts["train"])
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
                extra_policy=calibrate(seed, parts["train"], ds),
                large_arms=("large_mix", "adaptive_large", "head_large"),
            )
            (ROOT / f"policy-{seed}.json").write_text(json.dumps(state), encoding="utf8")
        del svc
    if not frozen:
        paired_intervals(paired, PAIRS, ds, parts["test"])


def diagnostics(official, first, second):
    stats = report(official, first, second, arms=ARMS, tags=TAGS)
    for name, row in stats.items():
        measured = [r for r in official if r.get("arm") == TAGS.get(name, name)]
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
