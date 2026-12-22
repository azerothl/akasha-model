"""Larger rule-labeled risk audit. Separate policies, no change to the official gate."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from align_cases import generate
from align_latency import blind
from align_official import EXTRA, PARENTS, build
from history_fit import segments
from history_official import batches
from relay_official import inputs, labels
from stream_official import GRID, calibration_inputs

from akasha_model.history_fusion import trigrams
from akasha_model.pattern_risk import PatternFields, PatternRisk
from akasha_model.relay_policy import partial_certificate
from akasha_model.risk_bound import certificate

ARMS = ("v0", *PARENTS, *EXTRA)
SIZES = dict(cal=600, risk=1200, test=1200)


def pack(rows):
    # The compact and large arms have no E5 input. Omit external embeddings.
    dummy = torch.empty(len(rows), 0)
    ids = torch.tensor([[trigrams(t) for t in segments(r)] for r in rows], device="cuda")
    result = []
    for row, (_, b) in zip(rows, batches(rows, (dummy, ids)), strict=True):
        b.pop("vec")
        result.append((blind(row), None, dict(native=b, base=b)))
    return result


def assess(seed, name, sets):
    cal, risk, test = sets
    # Fit and update only on the separate procedural calibration split.
    model = PatternRisk.fit(tuple(v[:400] for v in cal), tuple(v[400:] for v in cal))
    fields = PatternFields(model)
    rp = fields.predict(*risk[:3])
    _, rc = model.predict(*risk[:3])
    tp = fields.predict(*test[:3])
    m, tc = model.predict(*test[:3])
    y = test[3]
    truth = y.all(1)
    for n in (100, len(rc)):
        cut, bounds = certificate(rc[:n], ~risk[3][:n].all(1), GRID)
        threshold, partial = partial_certificate(rp[:n], risk[3][:n])
        take = tc >= cut
        emit = tp >= threshold
        selected = emit.any(1)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    arm=name,
                    n=n,
                    test=len(y),
                    hits=int(truth.sum()),
                    fields=int(y.sum()),
                    joint=float(np.mean((tc - truth) ** 2)),
                    marginal=float(np.mean((m - y) ** 2)),
                    cut=cut,
                    bounds=bounds,
                    accepted=int(take.sum()),
                    errors=int((take & ~truth).sum()),
                    threshold=threshold,
                    partial=partial,
                    dossiers=int(selected.sum()),
                    bad=int((emit & ~y).any(1).sum()),
                    emitted=int(emit.sum()),
                    wrong=int((emit & ~y).sum()),
                )
            ),
            flush=True,
        )


@torch.no_grad()
def main(folder):
    parts, ds, items = inputs(folder)
    source = parts["train"]

    def key(r):
        return json.dumps(r["context"], sort_keys=True)

    used = {key(r) for split in ("train", "cal", "risk", "test") for r in parts[split]}
    used.update(key(r) for r in generate(source, "train", 1200))
    cohorts = []
    for split, n in SIZES.items():
        rows = list(generate(source, split, n))
        keys = {key(r) for r in rows}
        assert len(keys) == n and used.isdisjoint(keys)
        used.update(keys)
        cohorts.append((pack(rows), *labels(rows, ds)))
    for seed in SEEDS:
        svc = build(seed, ds, items["test"])
        sets = {k: [] for k in ARMS}
        for data, y, domain in cohorts:
            outputs, _, _ = svc.run(data, ARMS)
            for k, raw in outputs.items():
                sets[k].append((*calibration_inputs(raw), domain, raw[:, :5] == y))
        for k, series in sets.items():
            assess(seed, k, series)
        del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]))
