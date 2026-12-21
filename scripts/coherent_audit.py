"""Paired official evaluation. Fit associations on train and calibrate before test."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from coherent_fit import OUT, SEEDS, read

from akasha_model.coherent import JointDecoder, error_risk, fit_success, signature
from akasha_model.hybrid_bench import paired
from akasha_model.selective import confidence


def main(folder):
    train, cal, risk, test = read(folder)
    rows = cal + risk + test
    workflows = sorted({r["workflow"] for r in train})
    decoders = {
        k: JointDecoder([r for r in train if r["workflow"] == k], "cuda") for k in workflows
    }
    y = torch.tensor([[q["label"] for q in r["questions"]] for r in rows], device="cuda")
    masks = {k: torch.tensor([r["workflow"] == k for r in rows], device="cuda") for k in workflows}
    assert all(signature(r) == decoders[r["workflow"]].schema for r in rows)
    results = {}
    for seed in SEEDS:

        def load(name, seed=seed):
            return torch.load(OUT / f"{name}-{seed}.pt", map_location="cuda", weights_only=True)

        v = load("v0")
        p = load("source")
        assert torch.equal(y[100:], v["label"])

        def report(name, pred, estimate, seed=seed):
            hit = pred == y[100:]
            exact = hit.all(1)
            keep = estimate[100:] <= torch.quantile(estimate[:100], 0.95, interpolation="higher")
            err = (~exact[100:]).float()
            results.setdefault(name, []).append(exact[100:].float().cpu().numpy())
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=name,
                        exact=float(1 - err.mean()),
                        field=float(hit[100:].float().mean()),
                        brier=float(((estimate[100:] - err) ** 2).mean()),
                        mean=float(estimate[100:].mean()),
                        kept=int(keep.sum()),
                        correct=int(exact[100:][keep].sum()),
                        workflow=[
                            float(hit[100:][mask[200:]].float().mean()) for mask in masks.values()
                        ],
                    )
                )
            )

        for name, t in (("v0", v["p"]), ("source", p[100:])):
            report(name, t.argmax(-1), 1 - confidence(t))
        scores = {k: d.scores(p[masks[k]]) for k, d in decoders.items()}

        def decode(w, scores=scores):
            pred = torch.empty_like(y)
            mass = torch.empty(len(y), device=y.device)
            for k, d in decoders.items():
                pred[masks[k]], mass[masks[k]] = d.decode(scores[k], w)
            return pred, mass

        def quality(w):
            correct = decode(w)[0][:100] == y[:100]
            return float(correct.all(1).float().mean() + 0.25 * correct.float().mean())

        weight = max((0.0, 0.05, 0.1, 0.2, 0.3, 0.5), key=quality)
        print(json.dumps(dict(seed=seed, weight=weight)))
        for name, w in (("calibrated", 0.0), ("joint", weight)):
            pred, mass = decode(w)
            if name == "joint":
                report("raw_joint", pred[100:], 1 - mass[100:])
            params = fit_success(mass[100:200], (pred[100:200] == y[100:200]).all(1))
            estimate = error_risk(mass, params)
            report(name, pred[100:], estimate[100:])
            if name == "joint":
                torch.save(
                    dict(
                        weight=w,
                        params=params,
                        cutoff=torch.quantile(estimate[100:200], 0.95, interpolation="higher"),
                        tables={k: (d.schema, d.options, d.bias) for k, d in decoders.items()},
                    ),
                    OUT / f"decoder-{seed}.pt",
                )
    for a in ("v0", "source"):
        print(
            json.dumps(
                dict(
                    comparison=a,
                    delta=paired(np.mean(results["joint"], 0) - np.mean(results[a], 0)),
                )
            )
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
