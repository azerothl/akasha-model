"""Blind customer turns, permuted evidence and controlled source ablations."""

import json
import sys
from pathlib import Path

import numpy as np
from coadapt_official import KINDS, build, frozen_policy, policy
from flow_stress import VIEWS, perturb
from jointcast_stress import main as stress
from relay_official import labels


def masked(rows, view):
    if view not in ("speaker", "permuted", "explicit"):
        yield from perturb(rows, view)
        return
    for row in rows:
        c = row["context"]
        history = c.get("thread", [])
        if len(history) < 3:
            yield row
            continue
        assert history[-1]["role"] == "customer" and history[-2]["role"] == "agent"
        # Repeat an existing agent reply after the final request. Do not copy
        # any answers or another dossier. Swap physical position, not timestamps.
        messages = [dict(msg, timestamp=i) for i, msg in enumerate([*history, history[-2]])]
        if view != "explicit":
            for msg in messages:
                msg["role"] = "unknown"
        if view == "permuted":
            messages[-1], messages[-2] = messages[-2], messages[-1]
        yield dict(row, context=dict(c, thread=messages))


def factory(seed, ds, samples):
    ranker, speaker, _ = frozen_policy(seed)
    return build(seed, ds, samples, ranker, speaker)


def audit(seed, svc, view, items, reference):
    if view not in ("speaker", "permuted", "explicit", "authority"):
        return
    ranker, _, state = frozen_policy(seed)
    fitted = {k: policy(state["models"][k], None) for k in KINDS}
    indices = [
        i
        for i, (r, _, _) in enumerate(items)
        if view == "authority" or len(r["context"].get("thread", [])) >= 3
    ]
    subset = [items[i] for i in indices]
    rows = [r for r, _, _ in subset]
    y, _ = labels(rows, svc.ds)
    if view != "authority":
        select = svc.preprocessors[KINDS[0]]
        restored = sum(
            select(row)["context"]["thread"][-1]["timestamp"] == len(row["context"]["thread"]) - 2
            for row in rows
        )
        print(json.dumps(dict(seed=seed, view=view, restored=restored, n=len(rows))), flush=True)
    # Keep weights, labels and base tensors fixed. Toggle only the speaker model.
    original = svc.preprocessors
    try:
        svc.preprocessors = dict.fromkeys(KINDS, ranker.filter)
        other, _, _ = svc.run(subset, KINDS)
    finally:
        svc.preprocessors = original
    out, cost, _ = svc.run(subset, KINDS, live=True, fitted=fitted)
    for k, raw in out.items():
        np.testing.assert_array_equal(reference[k][indices, :5], raw[:, :5])
        np.testing.assert_allclose(reference[k][indices, 5:], raw[:, 5:-7], atol=1e-5, rtol=1e-5)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    live=k,
                    view=view,
                    n=len(rows),
                    before=int((other[k][:, :5] == y).all(1).sum()),
                    after=int((raw[:, :5] == y).all(1).sum()),
                    ms=np.percentile(cost[k], [50, 95]).tolist(),
                    accept=int(raw[:, -6].sum()),
                    emit=int((raw[:, -5:] >= 0).sum()),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    stress(
        Path(sys.argv[1]),
        factory=factory,
        views=(*VIEWS, "explicit", "speaker", "permuted"),
        transform=masked,
        audit=audit,
    )
