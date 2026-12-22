"""Train both complete native stacks in five folds, then refit on all train rows."""

import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, decoders, partitions
from episode_audit import tuple_index
from foresight_roll import ORIGINS, domains
from history_fit import DEST
from latent_fit import load
from torch.nn import functional as F

from akasha_model.branch import NativeNCM
from akasha_model.history_fusion import trigrams
from akasha_model.refeed import evidence_features, folds
from akasha_model.scaleup import schedule
from akasha_model.stream_risk import _fit

ROOT = Path("runs/branch")


def fold_data(rows, train):
    ds = decoders([rows[j] for j in train])
    data = {}
    for task, d in ds.items():
        ix = [i for i in train if rows[i]["workflow"] == task]
        y = torch.tensor([[q["label"] for q in rows[j]["questions"]] for j in ix], device="cuda")
        data[task] = (torch.tensor(ix, device="cuda"), tuple_index(y, d.options))
    return ds, data


def fit(rows, train, seed, origin, windows, bank, keys, vec, ids):
    ds, data = fold_data(rows, train)
    torch.manual_seed(seed)
    net = NativeNCM(origin, len(ds)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02, fused=True)
    tasks = list(ds)
    for step, (domain, idx) in enumerate(schedule([len(x) for _, x, _, _ in windows], seed)):
        grams, x, y, z = windows[domain]
        idx = idx.cuda()
        h = net.encoder(grams[x[idx]])
        pred = net.first(h)
        loss = 0.25 * F.cross_entropy(pred @ z.T / 0.08, y[idx])
        t = step % len(tasks)
        task = tasks[t]
        ix, labels = data[task]
        i = torch.randint(len(ix), (48,), device="cuda")
        if step % 16 == 0:
            with torch.no_grad():
                codes = net.encoder(keys)
        scores, segments = net(t, ids[ix[i]], ds[task].options, 0.5 * ds[task].bias, bank, codes)
        loss = (
            loss
            + F.cross_entropy(scores, labels[i])
            + 0.4 * (1 - (segments * vec[ix[i]]).sum(-1).mean())
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    net.eval().requires_grad_(False)
    return net, ds, net.encoder(keys)


def train(seed, origin, rows, windows, bank, keys, vec, ids):
    split = folds(rows, seed)
    seen = np.zeros(len(rows), dtype=int)
    success = torch.empty(len(rows), device="cuda")
    n = len(set(r["workflow"] for r in rows))
    features = torch.empty(len(rows), 6 + n, device="cuda")
    for k in range(5):
        training = np.flatnonzero(split != k)
        net, ds, codes = fit(rows, training, seed, origin, windows, bank, keys, vec, ids)
        for t, (name, d) in enumerate(ds.items()):
            held = [j for j in np.flatnonzero(split == k) if rows[j]["workflow"] == name]
            assert held and not np.intersect1d(training, held).size
            scores, _ = net(t, ids[held], d.options, 0.5 * d.bias, bank, codes)
            y = torch.tensor(
                [[q["label"] for q in rows[j]["questions"]] for j in held], device="cuda"
            )
            features[held, :6] = evidence_features(scores, d.options)
            features[held, 6:] = torch.eye(n, device="cuda")[t]
            success[held] = (d.options[scores.argmax(1)] == y).all(1).float()
            seen[held] += 1
        print(seed, origin, "fold", k, len(training), int(success[split == k].sum()), flush=True)
    assert (seen == 1).all()
    w = _fit(features.double().cpu().numpy(), success.cpu().numpy())
    net, ds, codes = fit(rows, np.arange(len(rows)), seed, origin, windows, bank, keys, vec, ids)
    state = dict(
        tasks=list(ds),
        origin=origin,
        model=net.state_dict(),
        bias={k: 0.5 * d.bias for k, d in ds.items()},
        bank=bank,
        codes=codes,
        risk=torch.tensor(w, dtype=torch.float32),
    )
    torch.save(state, ROOT / f"native-{origin}-{seed}.pt")
    torch.save(
        dict(features=features, correct=success, fold=torch.tensor(split)),
        ROOT / f"held-{origin}-{seed}.pt",
    )
    print(seed, origin, "OOF", int(success.sum()), flush=True)


def main(folder):
    ROOT.mkdir(exist_ok=True, parents=True)
    rows = partitions(folder)["train"]
    vec, ids = load(DEST / "train.pt")
    assert len(rows) == len(vec) == len(ids) == 1000
    data = list(domains())
    bank = torch.cat([z for _, _, _, z, _ in data])
    keys = torch.tensor([trigrams(t, 64) for *_, targets in data for t in targets], device="cuda")
    windows = [(grams, x, y[:, 0], z) for grams, x, y, z, _ in data]
    assert sum(len(x) for _, x, _, _ in windows) == 343940
    for seed in SEEDS:
        for origin in ORIGINS:
            train(seed, origin, rows, windows, bank, keys, vec, ids)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
