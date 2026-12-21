"""One prepacked dossier per request, eager CUDA, including decision readback."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from coherent_fit import (
    OUT,
    SEEDS,
    attach,
    cache,
    chunks,
    read,
    source_model,
    train_v0,
)

from akasha_model.coherent import JointDecoder, error_risk
from akasha_model.hybrid_bench import predict
from akasha_model.selective import confidence


@torch.inference_mode()
def measure(baseline, source, config, packed):
    times = {"v0": [], "source": [], "joint": []}
    names = list(times)
    for i in range(-32, len(packed)):
        b, d = packed[i]
        j = i % 3
        for name in names[j:] + names[:j]:
            t = perf_counter()
            logits = predict(baseline, b) if name == "v0" else source.filter(b)[0]
            p = logits.softmax(-1)[None]
            if name == "joint":
                y, mass = d.decode(d.scores(p), config["weight"])
                risk = error_risk(mass, config["params"])
            else:
                y = p.argmax(-1)
                risk = 1 - confidence(p)
            torch.cat([y.float().flatten(), risk.flatten()]).cpu()
            if i >= 0:
                times[name].append((perf_counter() - t) * 1000)
    return {k: np.percentile(v, [50, 95]).tolist() for k, v in times.items()}


def main(folder):
    rows, cal, _, test = read(folder)
    baseline = chunks(rows, 4, 2)
    temp = chunks(cal, 8, 1)
    batches = attach(chunks(test, 1, 1), test, 1, 1)
    decoders = {
        k: JointDecoder([r for r in rows if r["workflow"] == k], "cuda")
        for k in sorted({r["workflow"] for r in rows})
    }
    packed = [
        (
            {k: v for k, v in b.items() if k not in ("label", "target", "valid", "valid_mask")},
            decoders[r["workflow"]],
        )
        for b, r in zip(batches, test, strict=True)
    ]
    for seed in SEEDS:
        v = train_v0(baseline, seed)
        cache(v, temp, batches[:1])
        m = source_model(seed)
        config = torch.load(OUT / f"decoder-{seed}.pt", weights_only=True, map_location="cuda")
        print(
            json.dumps(
                dict(seed=seed, bench="official", ms=measure(v.eval(), m.eval(), config, packed))
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
