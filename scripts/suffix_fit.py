"""Train candidate-conditioned suffix scores without access to test labels."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from episode_audit import tuple_index
from latent_fit import OUT, load
from torch.nn import functional as F

from akasha_model.suffix import Suffix

DEST = Path("runs/regret")


def restore(seed, ds):
    models = {}
    for task, d in ds.items():
        net = Suffix(d.options).cuda()
        net.load_state_dict(load(DEST / f"{task}-{seed}.pt"))
        torch.testing.assert_close(net.options, d.options)
        models[task] = net.eval()
    return models


def main(folder):
    DEST.mkdir(exist_ok=True, parents=True)
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        data = {k: load(OUT / f"{k}-{seed}.pt") for k in ("train", "cal")}
        torch.manual_seed(seed)
        for task, d in ds.items():
            items = {}
            for k, states in data.items():
                rows = parts[k]
                ids = [i for i, r in enumerate(rows) if r["workflow"] == task]
                x = [states[n][ids] for n in ("p", "z", "c")]
                y = torch.tensor(
                    [[q["label"] for q in rows[i]["questions"]] for i in ids], device="cuda"
                )
                items[k] = x, y
            net = Suffix(d.options).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=0.004, fused=True)
            x, y = items["train"]
            for _ in range(160):
                i = torch.randint(len(y), (64,), device="cuda")
                h = net.context(*(t[i] for t in x))
                logits = net.logits(h, net.histories(y[i]))
                loss = F.cross_entropy(logits.flatten(0, 1), y[i].flatten())
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.freeze()
            with torch.no_grad():
                x, y = items["cal"]
                prior = d.scores(x[0]) + old["weight"] * d.bias
                delta = net(*x, prior) - prior
                idx = tuple_index(y, d.options)
                scale = min(
                    (0.0, 0.125, 0.25, 0.5, 1.0),
                    key=lambda a: float(F.cross_entropy(prior + a * delta, idx)),
                )
                net.scale.fill_(scale)
                print(seed, task, scale, flush=True)
                torch.save(net.state_dict(), DEST / f"{task}-{seed}.pt")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
