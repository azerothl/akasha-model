"""Dispatch from context, then gather only the chosen cached prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from continuous_fit import SEEDS
from route_fit import OUT, read

from akasha_model.hybrid_bench import paired
from akasha_model.routing import ARMS, Router, describe, fit_tree


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    _, _, route, test = read(parser.parse_args().folder)
    workflows = np.array([r["workflow"] for r in test])
    diffs = []
    vs_latent = []
    for seed in SEEDS:
        cache = [torch.load(OUT / f"official-{seed}-{name}.pt", weights_only=True) for name in ARMS]
        n = len(route)
        p = torch.stack([r["p"] for r in cache], 1)
        label = cache[0]["label"]
        gold = cache[0]["target"]
        hits = p[:n].argmax(-1) == label[:n, None, :]
        costs = (
            (~hits.all(-1)).float()
            + 0.5 * (~hits).float().mean(-1)
            + 0.25 * (p[:n] - gold[:n, None]).square().sum(-1).mean(-1)
            + torch.tensor([0.0, 0.015, 0.035])
        )
        router = Router(
            fit_tree([describe(r["context"]) for r in route], costs.numpy(), depth=3, minimum=15)
        )
        router.save(OUT / f"official-router-{seed}.json")
        idx = torch.tensor([ARMS.index(router.select(r["context"])) for r in test])
        selected = p[n:][torch.arange(len(test)), idx]
        for name, x in zip((*ARMS, "routed"), (*p[n:].unbind(1), selected), strict=True):
            h = (x.argmax(-1) == label[n:]).numpy()
            exact = h.all(1).astype(float)
            if name == "v0":
                ref = exact
            if name == "latent":
                latent = exact
            if name == "routed":
                diffs.append(exact - ref)
                vs_latent.append(exact - latent)
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=name,
                        exact=exact.mean(),
                        field=h.mean(),
                        brier=(x - gold[n:]).square().sum(-1).mean().item(),
                        workflow={w: h[workflows == w].mean() for w in sorted(set(workflows))},
                        usage=idx.bincount(minlength=3).tolist() if name == "routed" else None,
                    )
                )
            )
    print(
        json.dumps(dict(paired=paired(np.mean(diffs, 0)), vs_latent=paired(np.mean(vs_latent, 0))))
    )


if __name__ == "__main__":
    main()
