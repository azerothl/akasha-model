"""Fine-tune a suffix model under random permutations and shrink domain calibration."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from episode_audit import logistic, tuple_index
from latent_fit import OUT, load
from suffix_fit import restore as previous
from torch.nn import functional as F

from akasha_model.orders import Orders

DEST = Path("runs/orders")


def restore(seed, ds):
    models = {}
    for task, d in ds.items():
        model = Orders(d.options).cuda()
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
        source = previous(seed, ds)
        data = {k: load(OUT / f"{k}-{seed}.pt") for k in ("train", "cal")}
        torch.manual_seed(seed)
        signals = []
        outcomes = []
        models = {}
        for j, (task, d) in enumerate(ds.items()):
            items = {}
            for k, states in data.items():
                rows = parts[k]
                ids = [i for i, r in enumerate(rows) if r["workflow"] == task]
                x = [states[n][ids] for n in ("p", "z", "c")]
                y = torch.tensor(
                    [[q["label"] for q in rows[i]["questions"]] for i in ids], device="cuda"
                )
                items[k] = x, y
            net = Orders(d.options).cuda()
            net.load_state_dict(source[task].state_dict(), strict=False)
            opt = torch.optim.AdamW(net.parameters(), lr=0.002, fused=True)
            x, y = items["train"]
            for _ in range(160):
                i = torch.randint(len(y), (64,), device="cuda")
                pos = torch.rand(64, 5, device="cuda").argsort(1)
                h = net.context(*(t[i] for t in x))
                logits = net.logits(h, net.ordered(y[i], pos))
                loss = F.cross_entropy(logits.flatten(0, 1), y[i].flatten())
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.prepare(tuple_index(y, d.options))
            with torch.no_grad():
                x, y = items["cal"]
                prior = d.scores(x[0]) + old["weight"] * d.bias
                net.scale.fill_(1)
                delta = net(*x, prior) - prior
                idx = tuple_index(y, d.options)
                scale = min(
                    (0.0, 0.125, 0.25, 0.5, 1.0),
                    key=lambda a: float(F.cross_entropy(prior + a * delta, idx)),
                )
                net.scale.fill_(scale)
                scores = prior + scale * delta
                domain = torch.eye(len(ds), device="cuda")[j].expand(len(y), -1)
                signals.append(torch.cat((net.signals(scores), domain), 1))
                outcomes.append(scores.argmax(1) == idx)
                models[task] = net
                print(seed, task, scale, flush=True)
        mu, std, w = logistic(torch.cat(signals), torch.cat(outcomes))
        coef = w[:-1] / std
        for j, (task, net) in enumerate(models.items()):
            net.calibration[:-1].copy_(coef[:6])
            net.calibration[-1].copy_(w[-1] - (mu * coef).sum() + coef[6 + j])
            torch.save(net.state_dict(), DEST / f"{task}-{seed}.pt")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
