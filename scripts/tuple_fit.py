"""Fit tuple compatibility on train, and estimate correctness on validation only."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from episode_audit import logistic, tuple_index
from latent_fit import OUT, load
from torch.nn import functional as F

from akasha_model.compact_world import SplitWorld
from akasha_model.tuple_energy import TupleEnergy

DEST = Path("runs/utility")


def features(split, d, w, p, z, c):
    prior = d.scores(p) + w * d.bias
    h = split.case.encode(torch.cat((split.native(z.mean(1)), c), 1))
    return h, prior


def restore(seed, ds):
    models = {}
    for task, d in ds.items():
        model = TupleEnergy(d.options).cuda()
        model.load_state_dict(load(DEST / f"{task}-{seed}.pt"))
        torch.testing.assert_close(model.options, d.options)
        models[task] = model.eval()
    return models


def main(folder):
    DEST.mkdir(exist_ok=True, parents=True)
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        split = SplitWorld(ds).cuda().eval().requires_grad_(False)
        split.load_state_dict(load(Path("runs/compact") / f"split-{seed}.pt"))
        data = {k: load(OUT / f"{k}-{seed}.pt") for k in ("train", "cal")}
        torch.manual_seed(seed)
        models = {}
        signals = []
        success = []
        for task, d in ds.items():

            def rows(k, task=task, d=d, data=data, split=split, old=old):
                ids = [i for i, r in enumerate(parts[k]) if r["workflow"] == task]
                p, z, c = [data[k][name][ids] for name in ("p", "z", "c")]
                y = torch.tensor(
                    [[q["label"] for q in parts[k][i]["questions"]] for i in ids], device="cuda"
                )
                return (p, z, *features(split, d, old["weight"], p, z, c)), tuple_index(
                    y, d.options
                )

            x, y = rows("train")
            model = TupleEnergy(d.options).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=0.003, fused=True)
            for _ in range(120):
                i = torch.randint(len(y), (64,), device="cuda")
                batch = [v[i] for v in x]
                scores = model(*batch)
                loss = F.cross_entropy(scores, y[i]) + 0.05 * (scores - batch[-1]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.freeze(y)
            with torch.no_grad():
                val, label = rows("cal")
                # Choose a single strength on held-out cross entropy.
                delta = model(*val) - val[-1]
                scale = min(
                    (0.0, 0.25, 0.5, 1.0),
                    key=lambda a: float(F.cross_entropy(val[-1] + a * delta, label)),
                )
                model.scale.fill_(scale)
                scores = model(*val)
                signals.append(model.diagnostics(val[0], scores, val[-1]))
                success.append(scores.argmax(1) == label)
                models[task] = model
                print(seed, task, scale, flush=True)
        mu, std, w = logistic(torch.cat(signals), torch.cat(success))
        for task, model in models.items():
            model.calibration[:-1].copy_(w[:-1] / std)
            model.calibration[-1].copy_(w[-1] - (mu * w[:-1] / std).sum())
            torch.save(model.state_dict(), DEST / f"{task}-{seed}.pt")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
