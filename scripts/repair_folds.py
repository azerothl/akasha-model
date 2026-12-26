"""Make out-of-fold predictions without using the historical full-train teacher."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from adaptive_official import SEEDS, partitions
from branch_native import fit as native
from episode_audit import tuple_index
from foresight_roll import domains
from history_fit import DEST
from latent_fit import load
from relay_fit import fit as transfer

from akasha_model.history_fusion import trigrams
from akasha_model.refeed import folds

ROOT = Path(os.environ.get("AKASHA_REPAIR_DIR", "runs/repair"))


def shadow(rows, indices, seed, windows, bank, keys, vec, ids):
    # The historical teacher and student both saw every training label.
    # Rebuild both networks, priors and soft supervision on this fold alone.
    large, ds, codes = native(rows, indices, seed, "scale", windows, bank, keys, vec, ids)
    small, _, _ = native(rows, indices, seed, "compact", windows, bank, keys, vec, ids)
    train = []
    bias = {name: 0.5 * d.bias for name, d in ds.items()}
    for t, (name, d) in enumerate(ds.items()):
        ix = [i for i in indices if rows[i]["workflow"] == name]
        y = torch.tensor([[q["label"] for q in rows[j]["questions"]] for j in ix], device="cuda")
        scores, _ = large(t, ids[ix], d.options, bias[name], bank, codes)
        # Soft transfer only reads the teacher logits.
        train.append(
            (name, ids[ix], tuple_index(y, d.options), d.options, None, (scores, None, None, None))
        )
    source = SimpleNamespace(net=small, state={"bias": bias})
    soft = transfer(seed, "soft", train, source, windows, save=False)
    return large, soft.net.eval().requires_grad_(False), ds, codes


def crossfit(seed, rows, windows, bank, keys, vec, ids):
    split = folds(rows, seed)
    assert np.bincount(split).tolist() == [200] * 5
    seen = np.zeros(len(rows), int)
    records = {}
    for k in range(5):
        ix = np.flatnonzero(split != k)
        large, small, ds, codes = shadow(rows, ix, seed, windows, bank, keys, vec, ids)
        for t, (name, d) in enumerate(ds.items()):
            held = [j for j in np.flatnonzero(split == k) if rows[j]["workflow"] == name]
            assert held and not np.intersect1d(ix, held).size
            outputs = [
                m(t, ids[held], d.options, 0.5 * d.bias, bank, codes)[0].cpu()
                for m in (large, small)
            ]
            records.setdefault(name, []).append((torch.tensor(held), *outputs))
            seen[held] += 1
        print(seed, "completed fold", k, flush=True)
    assert (seen == 1).all()
    result = {}
    for name, chunks in records.items():
        ix, large, small = [torch.cat(a) for a in zip(*chunks, strict=True)]
        order = ix.argsort()
        assert ix[order].tolist() == [i for i, row in enumerate(rows) if row["workflow"] == name]
        result[name] = (ix[order], large[order], small[order])
    torch.save(dict(records=result, split=torch.tensor(split)), ROOT / f"held-{seed}.pt")


def main(folder):
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = partitions(folder)["train"]
    vec, ids = load(DEST / "train.pt")
    data = list(domains())
    bank = torch.cat([z for _, _, _, z, _ in data])
    keys = torch.tensor([trigrams(t, 64) for *_, targets in data for t in targets], device="cuda")
    windows = [(grams, x, y[:, 0], z) for grams, x, y, z, _ in data]
    assert sum(len(x) for _, x, _, _ in windows) == 343940
    for seed in SEEDS:
        crossfit(seed, rows, windows, bank, keys, vec, ids)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
