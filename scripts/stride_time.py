"""Couple elapsed intervals to future-context feedback, checking two observation times."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, decoders, partitions
from blend_outcomes import branches, evaluate, parents, sources, train
from semantic_data import embed
from stream_transfer import travel_cuts
from stride_clock import collect
from torch.nn import functional as F

from akasha_model.history_fusion import trigrams

# Four processes x two observation times x two parents x three seeds x five variants.
FAMILY = 4 * 2 * 2 * len(SEEDS) * 5


def run(ds, source, view, rows, targets):
    keys = sorted({r[2] for r in rows})
    lookup = {x: i for i, x in enumerate(keys)}
    device = "cuda"
    inv = torch.tensor([lookup[r[2]] for r in rows], device=device)
    truth = torch.tensor([r[3] for r in rows], device=device)
    time = torch.tensor([r[4] for r in rows], device=device, dtype=torch.float32)
    parts = [
        torch.tensor([i for i, r in enumerate(rows) if r[1] == j], device=device) for j in range(4)
    ]
    assert all(len(p) > 0 for p in parts) and len(targets) >= 2
    options = (torch.arange(32, device=device)[:, None] >> torch.arange(5, device=device)) & 1
    ids = torch.tensor([[trigrams(t, 64) for t in x] for x in keys], device=device)
    codes = torch.tensor([trigrams(t, 64) for t in targets], device=device)
    test = parts[-1]
    with torch.no_grad():
        vectors = embed(targets)
        z = torch.stack([vectors[t] for t in targets])
        bank = F.normalize(z - z.mean(0), dim=-1)
    for seed in SEEDS:
        for parent, model in parents(ds, seed):
            data = branches(model, ids, bank, codes)
            x, a, b, meta = (v[inv] for v in data)
            timed = torch.cat((x, time), 1), a, b, torch.cat((time, meta), 1)
            for k in ("history", "adaptive", "time_history", "time_latent", "time_adaptive"):
                clock = k.startswith("time_")
                features = timed if clock else data
                index = torch.arange(len(rows), device=device) if clock else inv
                logits, weight = train(k.removeprefix("time_"), features, index, parts, truth)
                evaluate(
                    logits,
                    truth,
                    parts,
                    options,
                    family=FAMILY,
                    seed=seed,
                    source=source,
                    view=view,
                    parent=parent,
                    arm=k,
                    feedback=weight,
                    unique=len(inv[test].unique()),
                    timed=len({(r[2], r[4]) for r in rows if r[1] == 3}),
                )


def main(folder):
    ds = decoders(partitions(folder)["train"])
    for source, traces in sources():
        for view, rows, targets in collect(source, traces, travel_cuts()):
            run(ds, source, view, rows, targets)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
