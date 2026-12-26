"""Fit five-field latent residuals, tuning their strength on validation only."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from coherent_fit import OUT as PREVIOUS
from latent_prepare import OUT, SEEDS, partitions
from torch.nn import functional as F

from akasha_model.coherent import JointDecoder, error_risk, fit_success, signature
from akasha_model.hybrid_bench import paired
from akasha_model.latent_joint import Interactions, joint, predict_tuple
from akasha_model.selective import confidence


def load(path):
    return torch.load(path, weights_only=True, map_location="cuda")


def fit(d, x, y, w, seed, steps=90, schedule=None):
    torch.manual_seed(seed)
    m = Interactions().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.05, fused=True)
    label = (y[:, None] == d.options).all(-1).long().argmax(-1)
    assert torch.equal(d.options[label], y)
    for step in range(steps):
        idx = torch.randint(len(y), (96,), device="cuda") if schedule is None else schedule[step]
        p, z, c = [v[idx] for v in x]
        delta, a = m(p, z, c)
        scores, unary = joint(d, p, delta, w + a)
        loss = (
            F.cross_entropy(scores, label[idx]) / 5
            + F.cross_entropy(unary.flatten(0, 1), y[idx].flatten())
            + 0.08 * delta.square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.eval()


def run(seed, parts, aug):
    prior = load(PREVIOUS / f"decoder-{seed}.pt")
    data = {k: load(OUT / f"{k}-{seed}.pt") for k in parts}
    labels = {
        k: torch.tensor([[q["label"] for q in r["questions"]] for r in rows], device="cuda")
        for k, rows in parts.items()
    }
    w = prior["weight"]
    models = {}
    results = {}
    keys = ("cal", "risk", "test", "shift", "noise")
    for k in keys:
        results[k] = {}
    for task in sorted(prior["tables"]):
        schema, options, bias = prior["tables"][task]
        rows = [r for r in parts["train"] if r["workflow"] == task]
        d = JointDecoder(rows, "cuda")
        assert torch.equal(d.options, options)
        torch.testing.assert_close(d.bias, bias)
        masks = {
            k: torch.tensor([r["workflow"] == task for r in rows], device="cuda")
            for k, rows in parts.items()
        }
        assert all(
            signature(r) == schema for rows in parts.values() for r in rows if r["workflow"] == task
        )
        x = {k: tuple(data[k][f][masks[k]] for f in ("p", "z", "c")) for k in parts}
        train = (
            tuple(torch.cat(v) for v in zip(x["train"], x["aug"], strict=True))
            if aug
            else x["train"]
        )
        m = fit(d, train, labels["train"][masks["train"]].repeat(2 if aug else 1, 1), w, seed)
        models[task] = m.state_dict()
        with torch.no_grad():
            for k in keys:
                p = x[k][0]
                correction = m(*x[k])
                for scale in (0.0, 0.25, 0.5, 1.0):
                    pred, mass = results[k].setdefault(
                        scale,
                        (torch.empty_like(labels[k]), torch.empty(len(parts[k]), device="cuda")),
                    )
                    pred[masks[k]], mass[masks[k]] = predict_tuple(d, p, correction, w, scale)

    def quality(scale):
        hits = results["cal"][scale][0] == labels["cal"]
        return float(hits.all(1).float().mean() + hits.float().mean())

    scale = max((0.25, 0.5, 1.0), key=quality)
    y, t = results["risk"][scale]
    params = fit_success(t, (y == labels["risk"]).all(1))
    cutoff = torch.quantile(error_risk(t, params), 0.95, interpolation="higher")
    name = "latent" if aug else "plain"
    torch.save(
        dict(models=models, params=params, scale=scale, weight=w, cutoff=cutoff),
        OUT / f"{name}-{seed}.pt",
    )
    out = {}
    for k in ("test", "shift", "noise"):
        v = data[k]["v0"]
        old, mass = results[k][0.0]
        new, newmass = results[k][scale]
        arms = {name: (new, error_risk(newmass, params), cutoff)}
        if aug:
            arms.update(
                v0=(
                    v.argmax(-1),
                    1 - confidence(v),
                    torch.quantile(
                        1 - confidence(data["risk"]["v0"]), 0.95, interpolation="higher"
                    ),
                ),
                joint=(old, error_risk(mass, prior["params"]), prior["cutoff"]),
            )
        for arm, (pred, risk, limit) in arms.items():
            hits = pred == labels[k]
            exact = hits.all(1)
            keep = risk <= limit
            out[k, arm] = exact.float().cpu().numpy()
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=arm,
                        suite=k,
                        scale=scale if arm == name else 0,
                        exact=float(exact.float().mean()),
                        field=float(hits.float().mean()),
                        risk=float(risk.mean()),
                        brier=float(((risk - (~exact).float()) ** 2).mean()),
                        kept=int(keep.sum()),
                        correct=int((keep & exact).sum()),
                    )
                ),
                flush=True,
            )
    return out


if __name__ == "__main__":
    parts = partitions(Path(sys.argv[1]))
    runs = [run(s, parts, False) | run(s, parts, True) for s in SEEDS]
    for base in ("v0", "joint", "plain"):
        print(
            json.dumps(
                dict(
                    base=base,
                    delta=paired(np.mean([r["test", "latent"] - r["test", base] for r in runs], 0)),
                )
            )
        )
