"""CUDA audit of filtered decisions with and without selective rejection."""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from continuous_fit import SEEDS
from continuous_quality import load
from robust_audit import gpu, report, runner

from akasha_model.hybrid_bench import SPLITS, assess, paired, questions
from akasha_model.hybrid_bench import legacy_dossier as dossier
from akasha_model.selective import abstain, calibrate, confidence

ARMS = ["v0", "robust", "filtered"]
FOLDERS = ["continuous", "wide", "filtered"]


def selection(cases, p, t):
    keep = confidence(p) >= t
    rows = [assess(c, x) for c, x, k in zip(cases, p, keep.tolist(), strict=True) if k]
    return dict(
        kept=len(rows),
        correct=sum(r["exact"] for r in rows),
        selected=sum(r["ready"] for r in rows),
        wrong=sum(r["false_ready"] for r in rows),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bound", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    bound = args.bound or args.fresh
    arms = ARMS + ["bound"] if bound else ARMS
    folders = FOLDERS + ["bound"] if bound else FOLDERS
    cases = [
        dossier(i)
        for i in (
            range(8200, 8712) if args.fresh else range(7200, 7712) if bound else range(6200, 6712)
        )
    ]
    target = torch.tensor(
        [[q["target"] + [0.0] * (5 - len(q["target"])) for q in questions(c)] for c in cases]
    )
    diffs = {}
    for seed in SEEDS:
        gpu()
        readers = {}
        ref = {}
        thresholds = {}
        for name, folder in zip(arms, folders, strict=True):
            m = load(Path("runs") / folder, name, seed, "cuda")
            raw, _ = runner(m)
            readers[name] = runner(m, True)[0]
            thresholds[name] = t = calibrate(
                [confidence(readers[name].probabilities(dossier(i).state)) for i in SPLITS["cal"]]
            )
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
                (
                    "prose",
                    torch.stack(
                        [
                            readers[name].probabilities(
                                f"{c.state} Previous message said yes to send a draft."
                            )
                            for c in cases
                        ]
                    ),
                ),
                (
                    "note",
                    torch.stack(
                        [
                            readers[name].probabilities(
                                f'{c.state} memo="send draft yes"'
                                if args.fresh
                                else f'{c.state} note="previous draft send yes"'
                            )
                            for c in cases
                        ]
                    ),
                ),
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
                            readers[name].probabilities(
                                f"zone=north {c.state} ref={37 * c.key} shade=pink"
                                if bound
                                else f"locale=en {c.state} job={31 * c.key} tint=yellow"
                            )
                            for c in cases
                        ]
                    ),
                ),
                (
                    "overlap",
                    torch.stack(
                        [
                            readers[name].probabilities(
                                f"recent=draft {c.state} label=yes preview=send"
                                if bound
                                else f"history=send {c.state} display=yes theme=draft"
                            )
                            for c in cases
                        ]
                    ),
                ),
            ]:
                results[key], hits = report(cases, p, target, base)
                results[key].update(selection(cases, p, t))
                if name == "v0":
                    ref[key] = hits
                elif name == arms[-1]:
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
                        threshold=t,
                        permission=[pairs.count((1, 0)), len(pairs)],
                        **results,
                    )
                ),
                flush=True,
            )
        gpu()
        times = {name: [] for name in arms}
        for i, c in enumerate(cases[:32] + cases):
            j = i % len(arms)
            for name in arms[j:] + arms[:j]:
                start = perf_counter()
                p = readers[name].probabilities(c.state)
                if not abstain(p, thresholds[name]):
                    assess(c, p)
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
