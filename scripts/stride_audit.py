"""Check blind live graphs and report paired changes in each workflow."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from align_latency import restore
from align_official import Prepare as Legacy
from bridge_audit import risk_groups, run
from relay_official import inputs, labels
from stride_official import ARMS, build, load_policy, policy

from akasha_model.ledger import FOCUS
from akasha_model.stride import MODES


def compare(seed, ds, base, rows):
    y, d = labels(rows, ds)
    for t, idx in zip(ds, d.T.astype(bool), strict=True):
        if t in FOCUS:
            for k in MODES[1:]:
                np.testing.assert_allclose(
                    base[k][idx, :11], base["linked"][idx, :11], rtol=1e-5, atol=1e-5
                )
        for k, r in (
            ("linked", "evidence"),
            ("targeted", "specialized"),
            ("targeted", "linked"),
            ("mixture", "adaptive"),
            ("mixture", "linked"),
            ("early", "linked"),
        ):
            left, right = base[k][idx, :5], base[r][idx, :5]
            a, b = left == y[idx], right == y[idx]
            won, lost = a.all(1) & ~b.all(1), b.all(1) & ~a.all(1)
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        task=t,
                        comparison=[k, r],
                        changed=int((left != right).any(1).sum()),
                        won=int(won.sum()),
                        lost=int(lost.sum()),
                        delta=(a.sum(0) - b.sum(0)).tolist(),
                    )
                ),
                flush=True,
            )


@torch.no_grad()
def main(folder):
    parts, ds, items = inputs(folder)
    for seed in SEEDS:
        svc = build(seed, ds, items["test"], parts["train"])
        configs = load_policy(seed)["models"]
        fitted = {k: policy(c, restore(c) if k == "v0" else None) for k, c in configs.items()}
        base, _, _ = svc.run(items["test"], ARMS, live=True, fitted=fitted)
        compare(seed, ds, base, parts["test"])
        risk_groups(seed, svc, items, parts, fitted, base, arms=ARMS, adjusted=MODES)
        prep = svc.preparers["linked"].big
        prep.raw = prep.old.raw = True
        svc.preparers["v0"] = Legacy(None, raw=True)
        run(svc, seed, parts["test"], "clean", fitted, ARMS, base)
        del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]))
