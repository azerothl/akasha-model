"""Frozen NCM prefix forecasts and a separate human-labeled single-decision risk probe."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS, decoders, partitions
from bridge_data import ROOT
from bridge_folds import Native

from akasha_model.history_fusion import trigrams
from akasha_model.risk_bound import certificate


def candidate(seed, base, ds):
    state = torch.load(ROOT / f"native-{seed}--1.pt", map_location="cpu", weights_only=True)
    assert list(ds) == state["tasks"]
    net = Native(ds, state["widths"], base == "large").cuda()
    net.load_state_dict(state["models"][int(base == "large")])
    return net.requires_grad_(False).eval()


def read_human():
    import pyarrow.parquet as pq

    seen = set()
    columns = [
        "source",
        "state",
        "instructions",
        "options",
        "gold_index",
        "teacher_option_logprobs",
        "near_duplicate_of_train",
    ]
    for part in ("train", "validation", "test"):
        data = pq.read_table(ROOT / f"human/{part}-00000-of-00001.parquet", columns=columns)
        rows = []
        for r in data.to_pylist():
            key = " ".join(r["state"].casefold().split())
            if r["near_duplicate_of_train"] or not key or key in seen:
                continue
            seen.add(key)
            rows.append(r)
        yield rows


def raw(r):
    # Avoid externally calibrated probabilities, corrected targets and human votes.
    logit = np.asarray(r["teacher_option_logprobs"])
    if len(logit) != len(r["options"]) or not np.isfinite(logit).all():
        raise ValueError("invalid option scores")
    idx = int(logit.argmax())
    p = np.exp(logit - logit.max())
    p /= p.sum()
    return [
        1.0,
        p[idx],
        np.partition(p, -2)[-2],
        -np.sum(p * np.log(p.clip(1e-12))),
        len(p) / 8,
    ], idx == r["gold_index"]


def evaluate(source, seed, arm, features, y, parts):
    train, risk, test = parts
    x = features[train].double()
    target = y[train].double()
    w = x.new_zeros(x.size(1))
    reg = x.new_full((len(w),), 5.0)
    reg[:5] = 0.5
    reg[0] = 0.05
    for _ in range(10):
        p = (x @ w).sigmoid()
        h = x.T @ ((p * (1 - p))[:, None] * x) + reg.diag()
        w += torch.linalg.solve(h, x.T @ (target - p) - reg * w)
    scores = (features.double() @ w).sigmoid().cpu().numpy()
    y = y.cpu().numpy()
    # Six sources, one baseline, two frozen encoders with / without future, three seeds.
    cut, bounds = certificate(
        scores[risk], ~y[risk], (0.8, 0.9, 0.95, 0.975, 0.99), alpha=0.05 / (6 * (1 + 4 * 3))
    )
    take = scores[test] >= cut
    print(
        json.dumps(
            dict(
                seed=seed,
                source=source,
                arm=arm,
                n=[len(p) for p in parts],
                teacher=int(y[test].sum()),
                brier=float(np.mean((scores[test] - y[test]) ** 2)),
                cut=cut,
                best=min(v[-1] for v in bounds),
                accepted=int(take.sum()),
                errors=int((take & ~y[test]).sum()),
            )
        ),
        flush=True,
    )


@torch.no_grad()
def main(folder):
    ds = decoders(partitions(folder)["train"])
    groups = list(read_human())
    sources = sorted({r["source"] for r in groups[0]})
    assert len(sources) == 6
    for source in sources:
        rows, parts = [], []
        for group in groups:
            n = len(rows)
            rows.extend(r for r in group if r["source"] == source)
            parts.append(np.arange(n, len(rows)))
        x, y = zip(*(raw(r) for r in rows), strict=True)
        meta = torch.tensor(np.asarray(x), dtype=torch.float32, device="cuda")
        truth = torch.tensor(y, device="cuda")
        evaluate(source, 0, "raw", meta, truth, parts)
        ids = torch.tensor(
            [
                [
                    trigrams(t, 128)
                    for t in (r["state"], r["instructions"], " / ".join(r["options"]))
                ]
                for r in rows
            ],
            device="cuda",
        )
        for seed in SEEDS:
            for base in ("small", "large"):
                model = candidate(seed, base, ds).model
                seq = torch.cat([model.net.encoder(v) for v in ids.split(256)])
                for name, extra in (
                    ("history", seq.mean(1)),
                    ("future", torch.cat((seq.mean(1), model.forecast(seq, 3)), 1)),
                ):
                    evaluate(
                        source, seed, base + "_" + name, torch.cat((meta, extra), 1), truth, parts
                    )


if __name__ == "__main__":
    if "--forecast" in sys.argv:
        from dispatch_forecast import main as forecasts

        forecasts(Path(sys.argv[1]), factory=candidate)
    else:
        main(Path(sys.argv[1]))
