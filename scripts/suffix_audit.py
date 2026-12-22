"""Paired dossier bootstrap and independent metadata perturbation."""

import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, components, decoders, partitions
from latent_fit import OUT, load
from suffix_fit import restore


@torch.inference_mode()
def main(folder):
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for split in ("test", "noise", "shift"):
        rows = parts[split]
        y = torch.tensor([[q["label"] for q in r["questions"]] for r in rows], device="cuda")
        seeds = []
        for seed in SEEDS:
            _, _, _, old, _ = components(seed)
            data = load(OUT / f"{split}-{seed}.pt")
            nets = restore(seed, ds)
            pred = torch.empty(len(y), 2, 5, device="cuda", dtype=torch.long)
            for task, d in ds.items():
                mask = torch.tensor([r["workflow"] == task for r in rows], device="cuda")
                x = [data[k][mask] for k in ("p", "z", "c")]
                prior = d.scores(x[0]) + old["weight"] * d.bias
                scores = nets[task](*x, prior)
                pred[mask] = d.options[torch.stack((prior.argmax(1), scores.argmax(1)), 1)]
            seeds.append((pred == y[:, None]).all(-1).float().cpu().numpy())
        hits = np.stack(seeds)
        print(split, len(rows), hits.sum(1), hits.mean((0, 1)))
        if split == "test":
            delta = hits[:, :, 1] - hits[:, :, 0]
            print("wins losses", (delta > 0).sum(), (delta < 0).sum())
            # Resample dossiers within each schema. Preserve paired models and seed repeats.
            rng = np.random.default_rng(128)
            sampled = []
            for task in ds:
                a = delta.mean(0)[[r["workflow"] == task for r in rows]]
                sampled.append(rng.choice(a, size=(10000, len(a))).sum(1))
                print(task, len(a), a.mean())
            print("95% interval", np.percentile(sum(sampled) / len(rows), [2.5, 97.5]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
