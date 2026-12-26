"""Compare fixed latent rollout and adaptive discrete feedback on chronological loans."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, decoders, partitions
from align_fit import Candidate
from cascade_data import CUTS
from foresight_data import forecast_at, traces
from foresight_roll import domains, pack

from akasha_model.dispatch import fit_gain
from akasha_model.history_fusion import trigrams


def cohorts():
    cal, test = [], []
    for events in traces("loans"):
        if len(events) < 6:
            continue
        now = events[5][0]
        for j, rows in ((1, cal), (3, test)):
            if CUTS[j] <= now and now + 48 * 3600 < CUTS[j + 1]:
                r = forecast_at(events, now, CUTS[j + 1])
                if r:
                    rows.append(r)
    return cal, test


def paths(model, seq, bank, codes):
    free = model.horizons(seq)
    auto = [free[:, 0]]
    for _ in range(2):
        top = (auto[-1] @ bank.T).argmax(1)
        seq = torch.cat([seq[:, 1:], codes[top, None]], 1)
        auto.append(model.net.first(seq))
    logits = (torch.stack([free, torch.stack(auto, 1)], 2) @ bank.T) / 0.08
    p, idx = logits.softmax(-1).topk(2)
    prob = p[..., 0]
    gap = prob - p[..., 1]
    pred = idx[..., 0]
    agree = (pred[:, :, 0] == pred[:, :, 1]).float()
    # Horizon h can inspect previous guesses and the current alternatives,
    # never true previous events or later predictions.
    x = torch.cat([torch.ones_like(agree[:, :, None]), prob, gap, agree[:, :, None]], -1)
    return pred.cpu().numpy(), x.cpu().numpy()


def choose(pred, x, y, n):
    valid = y != -1
    hits = (pred == y[:, :, None]).astype(float)
    pick = np.zeros_like(y)
    gains = []
    for h in range(3):
        prefix = x[:, : h + 1, 1:].reshape(len(x), -1)
        features = np.column_stack([np.ones(len(x)), prefix])
        keep = valid[:n, h]
        # Unknown but observed pairs (-2) are always errors, never censored.
        w = fit_gain(features[:n][keep], hits[:n, h][keep], [0, 0.002], penalty=3.0)
        score = features @ w
        pick[:, h] = score.argmax(1)
        z = features[:n][keep]
        value = hits[:n, h][keep][np.arange(len(z)), pick[:n, h][keep]]
        # Fixed minimum expected accuracy of 35% for each emitted pair.
        gains.append(
            (
                features
                @ fit_gain(z, np.stack([np.zeros_like(value), value], 1), [0, 0.35], penalty=3.0)
            ).argmax(1)
        )
    depth = np.cumprod(np.stack(gains, 1), axis=1).astype(bool)
    result = np.take_along_axis(pred, pick[..., None], 2).squeeze(2)
    return result, depth, pick


@torch.no_grad()
def main(folder, *, factory=None):
    ds = decoders(partitions(folder)["train"])
    _, _, _, bank, targets = next(domains())
    cal, test = cohorts()
    ids, x, y = pack(cal + test, targets)
    grams = torch.tensor([trigrams(t, 64) for t in targets], device="cuda")
    n = len(cal)
    y = y.cpu().numpy()
    valid = y[n:] != -1
    for seed in SEEDS:
        for base in ("small", "large"):
            model = (
                Candidate(seed, base + "_map", ds) if factory is None else factory(seed, base, ds)
            ).model
            enc = model.net.encoder
            pred, features = paths(model, enc(ids)[x], bank, enc(grams))
            adaptive, mask, pick = choose(pred, features, y, n)
            for k, output in (
                ("latent", pred[:, :, 0]),
                ("feedback", pred[:, :, 1]),
                ("adaptive", adaptive),
                ("stop", adaptive),
            ):
                emit = mask[n:] if k == "stop" else np.ones_like(valid)
                hit = (output[n:] == y[n:]) & emit
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            base=base,
                            kind=k,
                            cal=n,
                            test=len(test),
                            n=valid.sum(0).tolist(),
                            hits=hit.sum(0).tolist(),
                            seen=(emit & valid).sum(0).tolist(),
                            complete=int(hit.all(1).sum()),
                            emitted=emit.sum(0).tolist(),
                            feedback=pick[n:].sum(0).tolist(),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
