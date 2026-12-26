"""Train only on the official training partition and its held-out predictions."""

import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, decoders, partitions
from bridge_fit import load_folds
from dispatch_fit import ROOT as PREVIOUS
from dispatch_fit import pack
from repair_fit import held_data

from akasha_model.blend import ARMS, TRACE, fit, observations, pool
from akasha_model.ledger import FOCUS, learn

ROOT = Path("runs/blend")


@torch.no_grad()
def main(folder):
    rows = partitions(folder)["train"]
    ds = decoders(rows)
    ROOT.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        compact = held_data(seed, rows)
        default = torch.load(PREVIOUS / f"held-{seed}.pt", weights_only=True, map_location="cpu")[
            "head_small"
        ]
        out = {name: default.clone() for name in ARMS}
        weights = {}
        for t, ix, scores, split in load_folds(seed, rows):
            if t in FOCUS:
                continue
            opts = ds[t].options.cpu()
            indices, _, old = compact[t]
            assert indices.tolist() == ix
            small = old.cpu()
            subset = [rows[i] for i in ix]
            x = torch.tensor([observations(r["context"]) for r in subset], dtype=torch.float32)
            y = torch.tensor([[q["label"] for q in r["questions"]] for r in subset])
            zero, three = scores[:, 4], scores[:, 7]
            head = torch.empty_like(three)
            for f in range(5):
                keep = [r for r, g in zip(subset, split, strict=True) if g != f]
                w = learn(keep, opts.numpy(), design=observations)
                head[split == f] = x[split == f] @ w
            inputs = (x, head, small, zero, three)
            assert all(torch.isfinite(z).all() for z in inputs)
            out["specialized"][ix] = pack(three if t == TRACE else small, opts)
            out["evidence"][ix] = pack(head, opts)
            for f in (*range(5), -1):
                take = split != f
                w = fit(*(z[take] for z in inputs), opts, y[take])
                assert torch.isfinite(w).all()
                if f == -1:
                    weights[t] = (learn(subset, opts.numpy(), design=observations), w)
                    gate = (x @ w[3:]).sigmoid()
                    print(seed, t, w[:3].tolist(), np.percentile(gate, [5, 50, 95]), flush=True)
                else:
                    for k in ("unfed", "fixed", "adaptive"):
                        out[k][np.asarray(ix)[~take]] = pack(pool(k, *inputs, w)[~take], opts)
        torch.save(dict(held=out, weights=weights), ROOT / f"fit-{seed}.pt")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
