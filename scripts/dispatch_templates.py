"""Check separate procedural families against the unchanged joint error criterion."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from align_cases import generate
from align_risk import SIZES, pack
from dispatch_official import build
from relay_official import inputs, labels
from stream_official import GRID, calibration_inputs

from akasha_model.ledger import SUPPORT
from akasha_model.pattern_risk import PatternRisk
from akasha_model.risk_bound import certificate

ARMS = ("v0", "small_mix", "large_mix", "head_small", "routed", "dynamic")
GROUPS = ("direct", "escalation", "balanced", "discrepancy")


def family(row):
    c = row["context"]
    if row["workflow"] == SUPPORT:
        return (
            "escalation"
            if any(
                word in c["thread"][-1]["text"]
                for word in ("supervisor", "human", "Escalate", "manager")
            )
            else "direct"
        )
    doc = c["invoice"]
    return (
        "balanced"
        if (
            doc["total_usd"] == c["purchase_order"]["total_usd"]
            and c["delivery"]["received_qty"] == doc["lines"][0]["qty"]
        )
        else "discrepancy"
    )


def evaluate(seed, k, sets):
    cal, risk, test = [data for data, _ in sets]
    model = PatternRisk.fit(tuple(v[:400] for v in cal), tuple(v[400:] for v in cal))
    _, rc = model.predict(*risk[:3])
    _, tc = model.predict(*test[:3])
    for name in GROUPS:
        left = sets[1][1] == name
        right = sets[2][1] == name
        assert left.any() and right.any()
        cut, bounds = certificate(
            rc[left],
            ~risk[3][left].all(1),
            GRID,
            alpha=0.05 / (len(GROUPS) * len(ARMS) * len(SEEDS)),
        )
        accept = right & (tc >= cut)
        hits = test[3].all(1)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    arm=k,
                    family=name,
                    risk=int(left.sum()),
                    test=int(right.sum()),
                    exact=int(hits[right].sum()),
                    fields=int(test[3][right].sum()),
                    best=min(r[-1] for r in bounds),
                    cut=cut,
                    accepted=int(accept.sum()),
                    errors=int((accept & ~hits).sum()),
                    brier=float(np.mean((tc[right] - hits[right]) ** 2)),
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
        cohorts.append((pack(rows), *labels(rows, ds), np.array([family(r) for r in rows])))
    for seed in SEEDS:
        svc = build(seed, ds, items["test"], source)
        sets = {k: [] for k in ARMS}
        for data, y, domain, groups in cohorts:
            outputs, _, _ = svc.run(data, ARMS)
            for k, raw in outputs.items():
                sets[k].append(((*calibration_inputs(raw), domain, raw[:, :5] == y), groups))
        for k, series in sets.items():
            evaluate(seed, k, series)
        del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]))
