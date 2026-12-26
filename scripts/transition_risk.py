"""Calibrate single-model risk with entire source workflows withheld."""

import torch
from episode_audit import logistic, restore, subset
from episode_data import OUT, SEEDS, TRAIN, load
from torch.nn import functional as F
from transition_fit import DEST, factor_inputs, fit, restore_step

from akasha_model.adaptive_joint import finite_cutoff
from akasha_model.episode import sparse_terms


def features(scores, raw, prior, terms, reference):
    p = scores.softmax(1)
    top = p.topk(2).values
    dist = 1 - (terms @ reference.T).amax(1)
    gap = (p - prior.softmax(1)).abs().sum(1)
    return torch.stack((raw.sigmoid(), 1 - top[:, 0], top[:, 1], dist, gap), 1)


def apply_calibration(x, params):
    mu, std, a = params
    return ((x - mu) / std @ a[:-1] + a[-1]).sigmoid()


def prepare(meta, states, seed, fold):
    head = restore(seed, fold)
    options = head[2].options
    tr = meta["train"]
    val = meta["validation"]
    keep = tr["domains"] != fold
    with torch.no_grad():
        x, p, *_ = factor_inputs(head, subset(states["train"], keep), tr["ids"][keep])
    if fold < 0:
        model = restore_step(DEST / f"step-{seed}-True.pt")
    else:
        model = fit(seed, x, p, tr["labels"][keep], options, True)
    with torch.no_grad():
        idx = (val["domains"] == fold) if fold >= 0 else (val["domains"] >= 0)
        x, p, *_ = factor_inputs(head, subset(states["validation"], idx), val["ids"][idx])
        scores, _, raw = model(x, p, options)
        terms = sparse_terms(tr["ids"][keep])
        idf = ((1 + len(terms)) / (1 + terms.sum(0))).log()
        query = F.normalize(sparse_terms(val["ids"][idx]) * idf)
        f = features(scores, raw, p, query, F.normalize(terms * idf))
        errors = (options[scores.argmax(1)] != val["labels"][idx]).any(1)
        return f, errors


def main():
    meta = load(OUT / "meta.pt")
    for seed in SEEDS:
        states = load(OUT / f"states-{seed}.pt")
        rows = [prepare(meta, states, seed, k) for k in (-1, *range(len(TRAIN)))]
        x, y = [torch.cat(items) for items in zip(*rows, strict=True)]
        params = logistic(x[::2], y[::2])
        threshold = finite_cutoff(apply_calibration(rows[0][0][1::2], params), 0.8).clamp_max(0.5)
        torch.save((params, threshold), DEST / f"risk-{seed}.pt")
        print(seed, float(threshold), flush=True)


if __name__ == "__main__":
    main()
