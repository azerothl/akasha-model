"""Fit an official schema-aware comparison on the original validation splits."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import SEEDS, attach, chunks, components, inputs, partitions
from episode_audit import tuple_index
from latent_latency import Replay, prepare
from torch.nn import functional as F
from transition_fit import DEST, official_inputs, restore_step

from akasha_model.composition import cutoff, fit_router, route
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence


def experts(b, v, m, d, w, net):
    x, prior = official_inputs(evidence(m, b), d, w)
    step = net(x, prior, d.options)[0]
    p = predict(v, b).softmax(-1)
    p = F.pad(p, (0, 5 - p.shape[-1])).reshape(-1, 5, 5)
    return torch.stack((d.scores(p), prior, step, step - w * d.bias), 1).softmax(-1)


@torch.no_grad()
def collect(rows, models):
    ps, targets = [], []
    width = max(len(args[2].options) for args in models.values())
    for task, args in models.items():
        group = [r for r in rows if r["workflow"] == task]
        p = torch.cat([experts(inputs(b), *args) for b in attach(chunks(group, 8, 1), group, 8, 1)])
        y = torch.tensor([[q["label"] for q in r["questions"]] for r in group], device="cuda")
        ps.append(F.pad(p, (0, width - p.size(-1))))
        targets.append(tuple_index(y, args[2].options))
    return torch.cat(ps), torch.cat(targets)


def make(args, params, cut):
    def forward(b):
        ps = experts(b, *args)
        chosen, risk, idx = route(ps, params)
        choices = args[2].options[torch.cat((ps.argmax(-1), chosen.argmax(1)[:, None]), 1)]
        return torch.cat((choices.flatten().float(), idx.float(), risk, (risk <= cut).float()))

    return forward


def main(folder):
    parts = partitions(folder)
    ds, packed = prepare(folder)
    y = torch.tensor([[q["label"] for q in r["questions"]] for r in parts["test"]])
    for seed in SEEDS:
        v, m, _, old, _ = components(seed)
        models = {
            k: (v, m, d, old["weight"], restore_step(DEST / f"{k}-{seed}.pt"))
            for k, d in ds.items()
        }
        params = fit_router(*collect(parts["cal"], models))
        ps, target = collect(parts["risk"], models)
        chosen, score, _ = route(ps, params)
        cut = cutoff(score, chosen.argmax(1) != target)
        with torch.inference_mode():
            calls = {}
            for task, args in models.items():
                fn = make(args, params, cut)
                calls[task] = Replay(fn, next(b for k, b in packed if k == task))
                for k, b in packed[::10]:
                    if k == task:
                        torch.testing.assert_close(fn(b).cpu(), calls[k](b), atol=1e-5, rtol=1e-5)
            elapsed = []
            outs = []
            for i in range(-32, len(packed)):
                k, b = packed[i]
                t = perf_counter()
                out = calls[k](b)
                dt = perf_counter() - t
                if i >= 0:
                    elapsed.append(1000 * dt)
                    outs.append(out)
            out = torch.stack(outs)
            hit = out[:, :25].reshape(-1, 5, 5) == y[:, None]
            accept = out[:, -1].bool()
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        exact=hit.all(-1).sum(0).tolist(),
                        fields=hit.sum((0, 2)).tolist(),
                        routes=out[:, -3].long().bincount(minlength=4).tolist(),
                        accepted=int(accept.sum()),
                        cut=float(cut),
                        ms=np.percentile(elapsed, [50, 95]).tolist(),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
