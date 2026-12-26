"""Cross-fit depth, branch and business utilities. Never read test scores during fitting."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, decoders, partitions
from align_cases import generate
from bridge_data import ROOT
from dispatch_fit import pack, utility

from akasha_model.bridge import NEW, fit_policy, select
from akasha_model.dispatch import facts
from akasha_model.ledger import FOCUS, learn
from akasha_model.refeed import folds


def load_folds(seed, rows):
    split = folds(rows, seed)
    data = {}
    for f in range(5):
        ck = torch.load(ROOT / f"native-{seed}-{f}.pt", weights_only=True, map_location="cpu")
        np.testing.assert_array_equal(np.flatnonzero(split != f), ck["train"].numpy())
        for t, (idx, scores) in ck["scores"].items():
            expected = [i for i in np.flatnonzero(split == f) if rows[i]["workflow"] == t]
            assert idx.tolist() == expected and scores.size(1) == 8 and torch.isfinite(scores).all()
            data.setdefault(t, []).append((idx, scores))
    for k, parts in data.items():
        ids, scores = [torch.cat(v) for v in zip(*parts, strict=True)]
        order = ids.argsort()
        assert ids[order].tolist() == [i for i, r in enumerate(rows) if r["workflow"] == k]
        yield k, ids[order].tolist(), scores[order], split[ids[order].numpy()]


def business(subset, task, split, x, options, extra):
    result = torch.zeros(len(x), len(options))
    if task in FOCUS:
        for f in range(5):
            keep = [r for r, g in zip(subset, split, strict=True) if g != f]
            w = learn(keep, options.cpu().numpy(), [r for r in extra if r["workflow"] == task])
            result[split == f] = torch.tensor(x[split == f], dtype=w.dtype) @ w
    return result


@torch.no_grad()
def main(folder):
    rows = partitions(folder)["train"]
    ds = decoders(rows)
    extra = list(generate(rows, "train", 1200))
    for seed in SEEDS:
        weights = {}
        out = {name: torch.empty(len(rows), 11) for name in NEW}
        for t, ix, scores, split in load_folds(seed, rows):
            options = ds[t].options.cpu()
            assert scores.shape == (len(ix), 8, len(options))
            subset = [rows[i] for i in ix]
            x = np.asarray([facts(r) for r in subset], dtype=float)
            y = torch.tensor([[q["label"] for q in r["questions"]] for r in subset])
            head = business(subset, t, split, x, options, extra)
            scores = torch.cat((scores, head[:, None]), 1)
            u = torch.stack([utility(s, options, y) for s in scores.unbind(1)], 1).numpy()
            weights[t] = fit_policy(x, u).tolist()
            # The risk model sees choices made without fitting the router on that case.
            gain = np.empty_like(u)
            for f in range(5):
                keep = split != f
                gain[~keep] = x[~keep] @ fit_policy(x[keep], u[keep])
            for name in NEW:
                index = [select(t, name, v) for v in gain]
                out[name][ix] = pack(scores[torch.arange(len(x)), index], options)
            print(seed, t, u.mean(0).round(3).tolist(), flush=True)
        assert set(weights) == set(ds)
        torch.save(out, ROOT / f"held-{seed}.pt")
        (ROOT / f"gain-{seed}.json").write_text(json.dumps(weights), encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
