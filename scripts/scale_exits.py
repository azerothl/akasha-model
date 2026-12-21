"""Counterfactual accuracy and gain error on all eight synthetic conditions."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from continuous_fit import SEEDS
from route_audit import views
from scale_audit import downstream
from scale_fit import ROOT, SIZES, base, chunks, read

from akasha_model.balanced import Balanced
from akasha_model.hybrid_bench import batch, dossier
from akasha_model.robust import features
from akasha_model.shared import valid_winners


def measure(m, b):
    x, c, route, _, gain, _ = m.controls(b, 5, 1)
    scores = torch.stack([m.exit_logits(b, x, c, i) for i in range(3)], 1)
    valid = valid_winners(b, scores.argmax(-1)).reshape(-1, 5, 3)
    hits = valid.all(1)
    quality = 0.5 * (~hits).float() + 0.5 * (~valid).float().mean(1)
    actual = quality[:, :1] - quality
    selected = hits.gather(1, route.argmax(-1))
    oracle = hits.any(1, keepdim=True)
    return torch.cat(
        [hits, selected, oracle, (gain[:, 0, 1:] - actual[:, 1:]).abs(), actual[:, 1:].abs()], 1
    )


@torch.inference_mode()
def main():
    cases = [dossier(i) for i in range(18000, 18512)]
    models = {(size, seed): downstream(size, seed) for size in SIZES for seed in SEEDS}
    for tag in views(cases[0]):
        data = [replace(c, state=views(c)[tag]) for c in cases]
        rows = {k: [] for k in models}
        for i in range(0, len(data), 32):
            chunk = data[i : i + 32]
            b = batch(chunk, "cuda", 1)
            b["features"] = (
                torch.stack([features(c.state, bind=True) for c in chunk])
                .repeat_interleave(5, 0)
                .cuda()
            )
            for k, m in models.items():
                rows[k].append(measure(m, b))
        for (size, seed), parts in rows.items():
            stats = torch.cat(parts).mean(0).tolist()
            print(
                json.dumps(
                    dict(
                        size=size,
                        seed=seed,
                        condition=tag,
                        accuracy=stats[:5],
                        gain_mae=stats[5:7],
                        zero_mae=stats[7:],
                    )
                ),
                flush=True,
            )


@torch.inference_mode()
def official(folder):
    batches = chunks(read(folder)[-1], 8, 1)
    for seed in SEEDS:
        for size in SIZES:
            m = Balanced(base()).cuda().eval()
            m.load_state_dict(
                torch.load(ROOT / f"model-{size}-{seed}.pt", weights_only=True, map_location="cuda")
            )
            stats = torch.cat([measure(m, b) for b in batches]).mean(0).tolist()
            print(
                json.dumps(
                    dict(
                        size=size,
                        seed=seed,
                        accuracy=stats[:5],
                        gain_mae=stats[5:7],
                        zero_mae=stats[7:],
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path)
    folder = parser.parse_args().official
    if folder:
        official(folder)
    else:
        main()
