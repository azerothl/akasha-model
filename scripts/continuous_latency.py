"""Alternate warmed, single-request V0 and continuous on one GPU."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from continuous_fit import SEEDS
from continuous_quality import load

from akasha_model.continuous import PreparedSchema
from akasha_model.hybrid_bench import (
    COLLATOR,
    assess,
    canonical,
    collate_items,
    links,
    predict,
    questions,
)
from akasha_model.hybrid_bench import legacy_dossier as dossier
from akasha_model.hybrid_codes import DIM, semantic_key


def schema():
    fields = [dict(q, id=str(i)) for i, q in enumerate(questions(dossier(0)))]
    for q in fields:
        del q["target"], q["label"]
    return fields


def eager(m, fields, state, sorted_choice):
    rows = []
    menus = []
    for q in fields:
        names = q.get("options", q.get("levels", ["false", "true"]))
        order = list(range(len(names)))
        if sorted_choice and q["type"] == "choice":
            order.sort(key=names.__getitem__)
        rows.append(COLLATOR.encode_question(state, dict(q, label=0), order))
        menus.append([names[i] for i in order])
    b = collate_items(rows, 0)
    if hasattr(m, "generator"):
        b["links"] = links([(list("01234"), [list("0123")])])
        keys = torch.zeros(5, 5, DIM)
        for i, (q, options) in enumerate(zip(fields, menus, strict=True)):
            for j, name in enumerate(options):
                keys[i, j] = semantic_key(q["type"], name)
        b["keys"] = keys
    b = {k: v.cuda() for k, v in b.items() if k not in ("label", "target", "token_budget")}
    return canonical(predict(m, b).softmax(-1), b).cpu()


@torch.inference_mode()
def measure(folder, seed, sorted_choice):
    fields = schema()
    paths = {}
    startup = {}
    for name in ("v0", "continuous"):
        model = load(folder, name, seed, "cuda")
        paths[name, "eager"] = lambda state, m=model: eager(m, fields, state, sorted_choice)
        for graph in (False, True):
            mode = "graph" if graph else "prepared"
            torch.cuda.synchronize()
            start = perf_counter()
            obj = PreparedSchema(
                model, fields, [list("0123")], canonical_choice=sorted_choice, graph=graph
            )
            torch.cuda.synchronize()
            startup[name, mode] = 1000 * (perf_counter() - start)
            paths[name, mode] = obj.probabilities
    times = {k: [] for k in paths}
    errors = {k: 0.0 for k in paths}
    mismatch = {k: 0 for k in paths}
    # Rotate mode pairs, reverse arm order every request.
    modes = ["eager", "prepared", "graph"]
    for i in range(-24, 512):
        case = dossier(320 + i)
        results = {}
        arms = ["v0", "continuous"] if i % 2 == 0 else ["continuous", "v0"]
        for mode in modes[i % 3 :] + modes[: i % 3]:
            for arm in arms:
                key = arm, mode
                start = perf_counter()
                p = paths[key](case.state)
                verdict = assess(case, p)
                elapsed = 1000 * (perf_counter() - start)
                if i >= 0:
                    times[key].append(elapsed)
                results[key] = p, verdict
        for k, (p, v) in results.items():
            ref, r = results[k[0], "eager"]
            errors[k] = max(errors[k], float((p - ref).abs().max()))
            mismatch[k] += int(
                not torch.equal(p.argmax(-1), ref.argmax(-1)) or r["ready"] != v["ready"]
            )
    for k, t in times.items():
        print(
            json.dumps(
                dict(
                    seed=seed,
                    canonical=sorted_choice,
                    arm=k[0],
                    mode=k[1],
                    ms=np.percentile(t, [50, 95, 99]).tolist(),
                    setup=startup.get(k),
                    max_error=errors[k],
                    mismatches=mismatch[k],
                    n=len(t),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    for seed in SEEDS:
        for canonical_choice in (False, True):
            measure(Path("runs/continuous"), seed, canonical_choice)
