"""Post-hoc abstention comparison on separate dossiers."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from continuous_fit import SEEDS
from continuous_quality import load
from robust_audit import gpu, runner

from akasha_model.hybrid_bench import SPLITS, assess
from akasha_model.hybrid_bench import legacy_dossier as dossier
from akasha_model.selective import agreement, calibrate, confidence


@torch.inference_mode()
def main():
    cases = [dossier(i) for i in range(9200, 9712)]
    for seed in SEEDS:
        gpu()
        readers = {
            k: runner(load(Path("runs") / folder, k, seed, "cuda"), True)[0]
            for k, folder in [("v0", "continuous"), ("bound", "bound"), ("robust", "wide")]
        }
        t = calibrate(
            [confidence(readers["bound"].probabilities(dossier(i).state)) for i in SPLITS["cal"]]
        )
        for key, states in [
            ("clean", [c.state for c in cases]),
            ("noise", [f"zone=north {c.state} ref={37 * c.key} shade=pink" for c in cases]),
            ("overlap", [f"recent=draft {c.state} label=yes preview=send" for c in cases]),
            ("note", [f'{c.state} memo="send draft yes"' for c in cases]),
            ("prose", [f"{c.state} Previous message said yes to send a draft." for c in cases]),
            ("other", [f"Earlier the user said read the draft. {c.state}" for c in cases]),
        ]:
            probs = {
                k: torch.stack([r.probabilities(s) for s in states]) for k, r in readers.items()
            }
            out = {}
            p = probs["bound"]
            for name in ("v0", "robust", "bound", "threshold", "agreement"):
                x = probs.get(name, p)
                keep = torch.ones(len(cases), dtype=torch.bool)
                if name == "threshold":
                    keep = confidence(p) >= t
                if name == "agreement":
                    keep = agreement(p, probs["robust"], t)
                rows = [assess(c, v) for c, v, k in zip(cases, x, keep.tolist(), strict=True) if k]
                out[name] = [
                    len(rows),
                    sum(r["exact"] for r in rows),
                    sum(r["ready"] for r in rows),
                    sum(r["false_ready"] for r in rows),
                ]
            print(json.dumps(dict(seed=seed, key=key, results=out)), flush=True)
        arms = ["v0", "bound", "agreement"]
        times = {k: [] for k in arms}
        for i, c in enumerate(cases[:32] + cases):
            j = i % 3
            for name in arms[j:] + arms[:j]:
                start = perf_counter()
                p = readers["v0" if name == "v0" else "bound"].probabilities(c.state)
                if name != "agreement" or agreement(p, readers["robust"].probabilities(c.state), t):
                    assess(c, p)
                if i >= 32:
                    times[name].append((perf_counter() - start) * 1000)
        print(
            json.dumps(
                dict(
                    seed=seed, ms={k: np.percentile(v, [50, 95]).tolist() for k, v in times.items()}
                )
            ),
            flush=True,
        )
        gpu()


if __name__ == "__main__":
    main()
