"""Paired stress tests and alternating end-to-end CUDA latency."""

import argparse
import json
import random
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from continuous_fit import SEEDS
from continuous_latency import schema
from continuous_quality import load

from akasha_model.continuous import PreparedSchema
from akasha_model.hybrid_bench import assess, dossier, paired, questions

ARMS = ["v0", "continuous", "robust"]


def runner(model, sort=False, rng=None):
    fields = schema()
    remap = torch.arange(5).repeat(5, 1)
    if rng:
        for i, q in enumerate(fields[:2]):
            opts = q["options"]
            order = list(range(len(opts)))
            rng.shuffle(order)
            if order == sorted(order):
                order.reverse()
            q["options"] = [opts[j] for j in order]
            remap[i, : len(opts)] = torch.tensor(order)
    r = PreparedSchema(model, fields, [list("0123")], canonical_choice=sort, graph=True)
    return r, remap


def report(cases, p, target, base):
    rows = [assess(c, x) for c, x in zip(cases, p, strict=True)]
    hits = np.array([r["exact"] for r in rows])
    return dict(
        exact=hits.mean(),
        ready=sum(r["ready"] for r in rows),
        errors=sum(r["false_ready"] for r in rows),
        brier=(p - target).square().sum(-1).mean().item(),
        changes=(base.argmax(-1) != p.argmax(-1)).any(-1).sum().item(),
        delta=(base - p).abs().max().item(),
    ), hits


def gpu():
    print(
        json.dumps(
            dict(
                gpu=subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,utilization.gpu,memory.free",
                        "--format=csv,noheader",
                    ],
                    text=True,
                ).strip()
            )
        ),
        flush=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wide", action="store_true")
    parser.add_argument(
        "--narrow-control",
        action="store_true",
        help="Evaluate original augmentation on the second cohort",
    )
    args = parser.parse_args()
    wide = args.wide or args.narrow_control
    cases = [dossier(i) for i in (range(4200, 4712) if wide else range(2400, 2912))]
    target = torch.tensor(
        [[q["target"] + [0.0] * (5 - len(q["target"])) for q in questions(c)] for c in cases]
    )
    diffs = {}
    for seed in SEEDS:
        gpu()
        readers = {}
        ref = {}
        for name in ARMS:
            m = load(
                Path(
                    ("runs/wide" if args.wide else "runs/robust")
                    if name == "robust"
                    else "runs/continuous"
                ),
                name,
                seed,
                "cuda",
            )
            raw, _ = runner(m)
            readers[name] = runner(m, True)[0]
            rng = random.Random(seed)
            variants = [runner(m, rng=rng) for _ in range(12)]
            base = torch.stack([raw.probabilities(c.state) for c in cases])
            perms = []
            for i, c in enumerate(cases):
                r, order = variants[i % len(variants)]
                perms.append(torch.zeros(5, 5).scatter(1, order, r.probabilities(c.state)))
            results = {}
            for key, p in [
                ("raw", base),
                ("perm", torch.stack(perms)),
                ("sorted", torch.stack([readers[name].probabilities(c.state) for c in cases])),
                (
                    "id",
                    torch.stack(
                        [
                            raw.probabilities(c.state.split(" id=")[0] + f" id={9999 - c.key}")
                            for c in cases
                        ]
                    ),
                ),
                (
                    "noise",
                    torch.stack(
                        [
                            raw.probabilities(
                                f"region=west {c.state} build={7 * c.key} mode=blue"
                                if wide
                                else f"lang=fr {c.state} ticket={31 * c.key} color=green"
                            )
                            for c in cases
                        ]
                    ),
                ),
            ]:
                results[key], hits = report(cases, p, target, base)
                if name == "v0":
                    ref[key] = hits
                elif name == "robust":
                    diffs.setdefault(key, []).append(hits - ref[key])
            pairs = [
                (
                    x[3].argmax().item(),
                    raw.probabilities(c.state.replace("access=yes ", "access=not allowed "))[3]
                    .argmax()
                    .item(),
                )
                for c, x in zip(cases, base, strict=True)
                if "access=yes " in c.state
            ]
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=name,
                        params=sum(x.numel() for x in m.parameters()),
                        permission=[pairs.count((1, 0)), len(pairs)],
                        **results,
                    )
                ),
                flush=True,
            )
        gpu()
        times = {name: [] for name in ARMS}
        for i, c in enumerate(cases[:32] + cases):
            j = i % 3
            for name in ARMS[j:] + ARMS[:j]:
                start = perf_counter()
                assess(c, readers[name].probabilities(c.state))
                ms = (perf_counter() - start) * 1000
                if i >= 32:
                    times[name].append(ms)
        print(
            json.dumps(
                dict(
                    seed=seed, ms={k: np.percentile(v, [50, 95]).tolist() for k, v in times.items()}
                )
            ),
            flush=True,
        )
        gpu()
    print(json.dumps({k: paired(np.mean(v, 0)) for k, v in diffs.items()}))


if __name__ == "__main__":
    main()
