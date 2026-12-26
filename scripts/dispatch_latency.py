"""Measure routing and host masks from unlabeled dossiers, including shuffled histories."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from align_latency import blind, restore
from align_official import Prepare as Legacy
from coadapt_stress import masked
from dispatch_official import ARMS, NEW, build, load_policy
from relay_official import inputs, labels
from stream_official import GRID

from akasha_model.ledger import FOCUS, SUPPORT
from akasha_model.risk_bound import certificate

TIMED = tuple(a for a in ARMS if a != "plain")
VIEWS = ("clean", "authority", "shift", "speaker", "permuted", "shuffled")


def shuffled(rows):
    rng = random.Random(8265)
    for r in rows:
        c = r["context"]
        if "thread" not in c:
            yield r
            continue
        msgs = [dict(m, timestamp=i, role="unknown") for i, m in enumerate(c["thread"])]
        rng.shuffle(msgs)
        yield dict(r, context=dict(c, thread=msgs))


def audit_roles(dialogue, original, masked_rows, view):
    counts = Counter()
    for r, case in zip(original, masked_rows, strict=True):
        if r["workflow"] != SUPPORT:
            continue
        gold = [m["role"] for m in r["context"]["thread"]]
        msgs = case["context"]["thread"]
        if not any(m["role"] == "unknown" for m in msgs):
            continue
        if len(msgs) > len(gold):
            gold.append("agent")
        pred = [m["role"] for m in dialogue.resolve(msgs)]
        counts["cases"] += 1
        counts["turns"] += len(gold)
        counts["correct"] += sum(a == b for a, b in zip(gold, pred, strict=True))
        counts["complete"] += int(gold == pred)
        counts["last"] += int(last(pred) == last(gold))
    print(json.dumps(dict(role=view, **counts)), flush=True)


def last(roles):
    return next((i for i in reversed(range(len(roles))) if roles[i] == "customer"), None)


def audit_risk(seed, svc, parts, items, fitted, baseline):
    risk, _, _ = svc.run(items["risk"], TIMED, live=True, fitted=fitted)
    for split, outputs in (("risk", risk), ("test", baseline)):
        y, d = labels(parts[split], svc.ds)
        for task, idx in zip(svc.ds, d.T.astype(bool), strict=True):
            for k, raw in outputs.items():
                correct = raw[idx, :5] == y[idx]
                score = raw[idx, -7]
                stats = dict(
                    seed=seed,
                    group=task,
                    arm=k,
                    split=split,
                    n=int(idx.sum()),
                    exact=int(correct.all(1).sum()),
                    fields=int(correct.sum()),
                    brier=float(np.mean((score - correct.all(1)) ** 2)),
                )
                if split == "risk":
                    cut, bounds = certificate(
                        score, ~correct.all(1), GRID, alpha=0.05 / len(svc.ds)
                    )
                    stats.update(cut=cut, best=min(b[-1] for b in bounds))
                print(json.dumps(stats), flush=True)


@torch.no_grad()
def main(folder):
    parts, ds, items = inputs(folder)
    clean = parts["test"]
    y = labels(clean, ds)[0]
    focus = np.array([r["workflow"] in FOCUS for r in clean])
    support = np.array([r["workflow"] == SUPPORT for r in clean])
    for seed in SEEDS:
        svc = build(seed, ds, items["test"], parts["train"])
        params = load_policy(seed)["models"]
        fitted = {k: restore(params[k]) for k in TIMED}
        baseline, _, paths = svc.run(items["test"], TIMED, live=True, fitted=fitted)
        audit_risk(seed, svc, parts, items, fitted, baseline)
        prep = svc.preparers["dynamic"]
        prep.raw = True
        svc.preparers["v0"] = Legacy(None, raw=True)
        for view in VIEWS:
            rows = (
                clean
                if view == "clean"
                else list(shuffled(clean) if view == "shuffled" else masked(clean, view))
            )
            np.testing.assert_array_equal(labels(rows, ds)[0], y)
            if view in ("speaker", "permuted", "shuffled") and seed == SEEDS[0]:
                audit_roles(prep.dialogue, clean, rows, view)
            requests = [(blind(r), None, dict(native={}, base={})) for r in rows]
            outputs, costs, routes = svc.run(requests, TIMED, live=True, fitted=fitted)
            for k, raw in outputs.items():
                changed = (raw[:, :5] != baseline[k][:, :5]).any(1)
                if view == "clean" or (view == "authority" and k in NEW):
                    np.testing.assert_allclose(raw, baseline[k], atol=1e-5, rtol=1e-5)
                    assert routes[k] == paths[k]
                if k == "head_small":
                    np.testing.assert_allclose(raw[focus, :11], outputs["head_large"][focus, :11])
                correct = raw[:, :5] == y
                times = np.array(costs[k])
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            arm=k,
                            view=view,
                            changed=int(changed.sum()),
                            support=int(correct[support].all(1).sum()),
                            exact=int(correct.all(1).sum()),
                            fields=int(correct.sum()),
                            focus=int(correct[focus].all(1).sum()),
                            focused_fields=int(correct[focus].sum()),
                            focused_ms=float(np.percentile(times[focus], 95)),
                            routes=dict(Counter(routes[k])),
                            accepted=int(raw[:, -6].sum()),
                            emitted=int((raw[:, -5:] >= 0).sum()),
                            ms=np.percentile(times, [50, 95]).tolist(),
                        )
                    ),
                    flush=True,
                )
        del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]))
