"""Compare single-dossier CUDA graphs, including routing and rejection."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import OUT, SEEDS, components, load
from latent_latency import Replay, make, prepare

from akasha_model.adaptive_joint import proposals, select
from akasha_model.coherent import error_risk
from akasha_model.latent_joint import evidence


def decision(name, v, m, d, cfg, net, route):
    simple = make(name, v, m, d, cfg, net)

    def forward(b):
        if name == "router":
            p, z, c = evidence(m, b)
            y, mass, _ = select(
                proposals(d, p, z, c, net, cfg["weight"], cfg["scale"]), route["router"]
            )
            risk = error_risk(mass, route["params"])
            out = torch.cat((y.flatten().float(), risk))
        else:
            out = simple(b)
        return torch.cat((out, (out[-1:] <= route["cuts"][name]).float()))

    return forward


@torch.inference_mode()
def measure(seed, ds, packed):
    v, m, cfg, old, nets = components(seed)
    route = load(OUT / f"route-{seed}.pt")
    fns = {}
    configs = dict(v0=None, joint=old, latent=cfg, router=cfg)
    for task, d in ds.items():
        b = next(b for k, b in packed if k == task)
        for name, config in configs.items():
            fn = decision(name, v, m, d, config, nets[task], route)
            fns[task, name] = (fn, Replay(fn, b))
    # Verify parity outside the timed interval.
    for task, b in packed:
        for name in configs:
            fn, replay = fns[task, name]
            torch.testing.assert_close(fn(b).cpu(), replay(b), atol=1e-5, rtol=1e-5)
    times = {name: [] for name in configs}
    names = list(times)
    for i in range(-32, len(packed)):
        task, b = packed[i]
        j = i % len(names)
        for name in names[j:] + names[:j]:
            t = perf_counter()
            fns[task, name][1](b)
            if i >= 0:
                times[name].append((perf_counter() - t) * 1000)
    print(
        json.dumps(
            dict(
                seed=seed,
                bench="official",
                ms={k: np.percentile(v, [50, 95]).tolist() for k, v in times.items()},
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    data = prepare(Path(sys.argv[1]))
    for seed in SEEDS:
        measure(seed, *data)
