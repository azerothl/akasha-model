"""Frozen transfer of the service and independently trained five-flag readouts."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from align_latency import blind
from align_official import Prepare as Legacy
from blend_outcomes import evaluate, parents
from blend_probes import readout
from history_fit import segments
from relay_official import inputs
from stride_data import artifact, incident, trace_case
from stride_official import ARMS, build

from akasha_model.blend import SECURITY, TRACE
from akasha_model.history_fusion import trigrams
from akasha_model.stride import inputs as design


def groups(*, decisions=False):
    import pyarrow.parquet as pq

    data = [[], [], [], [], []]
    seen = set()
    for name in ("train", "validation", "test", "hard_evaluation"):
        raw = pq.read_table(
            artifact("trace-" + name),
            columns=[
                "scenario_id",
                "tool_calls",
                "tool_outputs",
                "task_description",
                "user_constraints",
                "evaluation_labels",
            ],
        )
        for r in raw.to_pylist():
            key = r["scenario_id"]
            if key in seen:
                raise ValueError("scenario overlap")
            seen.add(key)
            bucket = hashlib.sha256(key.encode()).digest()[0] % 2
            j = {"train": 0, "validation": 1 + bucket, "test": 3, "hard_evaluation": 4}[name]
            data[j].append(trace_case(r))
    yield TRACE, data
    with artifact("fact_alerts").open(encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda v: v["timestamp"])
    cuts = ("2025-05-10", "2025-05-25", "2025-06-10")
    data = [[], [], [], []]
    seen = set()
    for r in rows:
        if r["alert_id"] in seen:
            raise ValueError("repeated alert")
        seen.add(r["alert_id"])
        data[sum(r["timestamp"] >= t for t in cuts)].append(incident(r, hide_severity=decisions))
    yield SECURITY, data


@torch.no_grad()
def frozen(seed, svc, task, template, cases, split, decisions):
    requests = []
    for c, _ in cases:
        row = blind(dict(template, context=c))
        requests.append((row, None, dict(native={}, base={})))
    out, _, _ = svc.run(requests, ARMS, live=True)
    if decisions:
        # Diagnostic associations only. A violation does not specify the correct intervention.
        truth = np.array([not y[2] if task == TRACE else y for _, y in cases])
        predictions = {k: v[:, 0] == 3 if task == TRACE else v[:, 2] >= 3 for k, v in out.items()}
    else:
        truth = np.array([y[3 if task == TRACE else 0] for _, y in cases])
        predictions = {k: v[:, 2] == 3 if task == TRACE else v[:, 3] == 1 for k, v in out.items()}
    for name, pred in predictions.items():
        positives = int(truth.sum())
        assert 0 < positives < len(cases)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    transfer=task,
                    split=split,
                    arm=name,
                    n=len(truth),
                    positive=positives,
                    hits=int((pred == truth).sum()),
                    predicted=int(pred.sum()),
                    decisions=decisions,
                    caught=int((pred & truth).sum()),
                    won=int(((pred == truth) & (predictions["specialized"] != truth)).sum()),
                    lost=int(((pred != truth) & (predictions["specialized"] == truth)).sum()),
                    balanced=float((pred[truth].mean() + (~pred[~truth]).mean()) / 2),
                )
            ),
            flush=True,
        )


def probe(ds, task, data):
    sizes = np.cumsum([0, *map(len, data)])
    parts = [torch.arange(a, b, device="cuda") for a, b in zip(sizes, sizes[1:], strict=False)]
    cases = sum(data, [])
    y = torch.tensor([v for _, v in cases], dtype=torch.long, device="cuda")
    truth = (y * (1 << torch.arange(5, device="cuda"))).sum(1)
    opts = (torch.arange(32, device="cuda")[:, None] >> torch.arange(5, device="cuda")) & 1

    def texts(c):
        v = segments(dict(context=c))
        if task == TRACE:
            v[1] = json.dumps(c["observed_actions"])
        return v

    ids = torch.tensor([[trigrams(t, 128) for t in texts(c)] for c, _ in cases], device="cuda")
    meta = torch.tensor([design(task, c) for c, _ in cases], device="cuda", dtype=torch.float32)

    def score(name, seed, x):
        logits = readout(x, y, parts[0], opts, [2] * 5)
        for j, test in enumerate(parts[3:]):
            evaluate(
                logits,
                truth,
                [*parts[:3], test],
                opts,
                source=task,
                arm=name,
                seed=seed,
                split=("test", "hard")[j],
                family=3 * (1 + 4 * len(SEEDS)),
            )

    score("facts", 0, meta)
    for seed in SEEDS:
        for base, model in parents(ds, seed):
            with torch.no_grad():
                seq = torch.cat([model.net.encoder(v) for v in ids.split(256)])
                future = torch.cat([model.forecast(x, 3) for x in seq.split(256)])
                history = torch.cat([seq.flatten(1), meta], 1)
            score(base + "_history", seed, history)
            score(base + "_future", seed, torch.cat([history, future], 1))


def main(folder, *, decisions=False):
    parts, ds, items = inputs(folder)
    cohorts = list(groups(decisions=decisions))
    if not decisions:
        for task, data in cohorts:
            probe(ds, task, data)
    with torch.no_grad():
        for seed in SEEDS:
            svc = build(seed, ds, items["test"], parts["train"])
            prep = svc.preparers["linked"].big
            prep.raw = prep.old.raw = True
            svc.preparers["v0"] = Legacy(None, raw=True)
            for task, data in cohorts:
                template = next(r for r in parts["train"] if r["workflow"] == task)
                for j, test in enumerate(data[3:]):
                    frozen(seed, svc, task, template, test, ("test", "hard")[j], decisions)
            del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]), decisions="--decisions" in sys.argv)
