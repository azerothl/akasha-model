"""Interleave locked official CUDA graph comparisons."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_latency import OUT, decision
from adaptive_official import SEEDS, components, load
from latent_latency import Replay, prepare, read
from transition_fit import DEST, official_inputs, restore_step

from akasha_model.latent_joint import evidence


def candidate(m, d, weight, net):
    def forward(b):
        scores, _, risk = net(*official_inputs(evidence(m, b), d, weight), d.options)
        return torch.cat((d.options[scores.argmax(1)].float().flatten(), risk.sigmoid()))

    return forward


@torch.inference_mode()
def run(folder):
    ds, packed = prepare(folder)
    rows = read(folder)[-1]
    y = torch.tensor([[q["label"] for q in r["questions"]] for r in rows])
    for seed in SEEDS:
        v, m, cfg, old, nets = components(seed)
        route = load(OUT / f"route-{seed}.pt")
        graphs = {}
        names = ["v0", "joint", "step"]
        for task, d in ds.items():
            b = next(b for k, b in packed if k == task)
            for name in names:
                if name == "step":
                    fn = candidate(m, d, old["weight"], restore_step(DEST / f"{task}-{seed}.pt"))
                else:
                    fn = decision(name, v, m, d, old, nets[task], route)
                graphs[task, name] = (fn, Replay(fn, b))
        for task, b in packed[::10]:
            for name in names:
                fn, g = graphs[task, name]
                torch.testing.assert_close(fn(b).cpu(), g(b), atol=1e-5, rtol=1e-5)
        times = {k: [] for k in names}
        outputs = {k: [] for k in names}
        for i in range(-32, len(packed)):
            task, b = packed[i]
            j = i % len(names)
            for k in names[j:] + names[:j]:
                start = perf_counter()
                out = graphs[task, k][1](b)
                elapsed = (perf_counter() - start) * 1000
                if i >= 0:
                    times[k].append(elapsed)
                    outputs[k].append(out)
        for k in names:
            out = torch.stack(outputs[k])
            hit = out[:, :5] == y
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=k,
                        exact=int(hit.all(1).sum()),
                        fields=int(hit.sum()),
                        brier=float((out[:, 5] - (~hit.all(1)).float()).square().mean()),
                        ms=np.percentile(times[k], [50, 95]).tolist(),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
