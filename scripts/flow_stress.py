"""Probe archived evidence, reversed versions and trust versus recency."""

import json
import sys
from pathlib import Path

import numpy as np
from flow_official import RANKED, build, load_ranker, policy
from jointcast_stress import main as stress
from jointcast_views import variants

from akasha_model.editions import record_key, replace_value, value

VIEWS = ("order", "noise", "shift", "newest", "swapped", "authority")


def perturb(rows, view):
    if view in ("order", "noise", "shift"):
        yield from variants(rows, view)
        return
    if view not in VIEWS:
        raise ValueError(view)
    groups = {}
    for row in rows:
        groups.setdefault(row["workflow"], []).append(row)
    pos = dict.fromkeys(groups, 0)
    for i, row in enumerate(rows):
        name = row["workflow"]
        group = groups[name]
        # Pair by position only. Keep the visible root stale in both permutations.
        old = group[(pos[name] + 1) % len(group)]["context"]
        pos[name] += 1
        context = row["context"]
        key = record_key(context)
        stale, live = value(old, key), value(context, key)
        trusted = view == "authority"
        revisions = [
            dict(source="primary", revision=100 + 2 * i, value=live),
            dict(
                source="replica" if trusted else "primary",
                revision=100 + 2 * i + (1 if trusted else -1),
                value=stale,
            ),
        ]
        if bool(i % 2) != (view == "swapped"):
            revisions.reverse()
        c = dict(replace_value(context, key, stale), revisions=revisions)
        yield dict(row, context=c)


def factory(seed, ds, samples):
    ranker, _ = load_ranker(seed)
    for view in VIEWS:
        rows = [r for r, _, _ in samples]
        changed = list(perturb(rows, view))
        restored = sum(
            ranker.filter(v)["context"] == r["context"] for r, v in zip(rows, changed, strict=True)
        )
        print(json.dumps(dict(seed=seed, restored=restored, view=view, n=len(rows))), flush=True)
    return build(seed, ds, samples, ranker)


def timed(seed, svc, view, items, reference):
    if view not in ("shift", "authority"):
        return
    _, state = load_ranker(seed)
    fitted = {k: policy(state["models"][k], None) for k in RANKED}
    out, cost, _ = svc.run(items, tuple(RANKED), live=True, fitted=fitted)
    for k, raw in out.items():
        np.testing.assert_array_equal(reference[k][:, :5], raw[:, :5])
        np.testing.assert_allclose(reference[k][:, 5:], raw[:, 5:-7], atol=1e-5, rtol=1e-5)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    live=k,
                    view=view,
                    ms=np.percentile(cost[k], [50, 95]).tolist(),
                    accept=int(raw[:, -6].sum()),
                    emit=int((raw[:, -5:] >= 0).sum()),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    stress(Path(sys.argv[1]), factory=factory, views=VIEWS, transform=perturb, audit=timed)
