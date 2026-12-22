"""Benchmark actual two-pass dispatch with field-level abstention and CUDA Graphs."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from adaptive_official import SEEDS, components, partitions
from branch_official import Branch
from delta_fit import heads
from history_fit import DEST, memory
from history_official import batches
from latent_fit import load
from latent_latency import Replay, prepare
from relay_fit import KINDS, ROOT, Compact
from stream_official import (
    Serve,
    calibration_inputs,
    evaluate,
    model_fn,
    pack,
    paired_intervals,
    prepared,
)
from stream_official import replay as replay_joint
from suffix_fit import restore

from akasha_model.relay_policy import Gain, Partial, partial_certificate
from akasha_model.stream_risk import Hierarchy

BASE = ("v0", "plain", "greedy", "fix", "light", *KINDS)
CASCADE = {
    "light_open": ("light", False),
    "light_cap": ("light", True),
    "soft_open": ("soft", False),
    "soft_cap": ("soft", True),
    "open": ("structure", False),
    "cap": ("structure", True),
}
ARMS = (*BASE, *CASCADE)
PAIRS = (
    ("soft", "ce"),
    ("structure", "ce"),
    ("ce", "light"),
    ("soft", "v0"),
    ("soft_open", "soft"),
    ("soft_open", "fix"),
    ("soft_cap", "soft"),
    ("structure", "soft"),
    ("fix", "v0"),
    ("structure", "light"),
    ("soft", "light"),
    ("pairs", "soft"),
    ("structure", "pairs"),
    ("structure", "fix"),
    ("open", "structure"),
    ("cap", "structure"),
    ("light_open", "light"),
    ("light_cap", "light"),
    ("open", "fix"),
    ("cap", "fix"),
    ("light_open", "fix"),
    ("structure", "v0"),
    ("open", "v0"),
    ("cap", "v0"),
)


def labels(rows, ds):
    y = np.array([[q["label"] for q in r["questions"]] for r in rows])
    domain = np.array([[int(t == row["workflow"]) for t in ds] for row in rows])
    return y, domain


def service(seed, ds, samples, *, base=BASE, arms=ARMS, candidates=None):
    v, m, _, old, _ = components(seed)
    suffix = restore(seed, ds)
    readers = heads(seed, ds)
    mem = memory(seed, ds)
    students = Branch().students(seed, ds)
    if candidates is None:
        candidates = {kind: Compact(seed, kind, ds) for kind in KINDS}
    students["candidates"].update(candidates)
    calls = {}
    for task, d in ds.items():
        sample = next(b for row, _, b in samples if row["workflow"] == task)
        for arm in base:
            fn = model_fn(
                arm, d, suffix[task], old["weight"], v, m, readers[task], mem, students, task
            )
            calls[task, arm] = fn, Replay(fn, prepared(arm, sample))
    experiment = SimpleNamespace(arms=arms, base=arms, limited={}, routed={}, refinement={})
    return Serve(ds, calls, {}, {}, experiment)


def dispatch(svc, sets):
    svc.experiment.refinement = {a: (CASCADE[a][0], "fix", g) for a, g in sets.items()}


def checked(svc, items, check=False):
    outs, times, routes = svc.run(items, svc.experiment.arms, check=check)
    for name, (first, second, gate) in svc.experiment.refinement.items():
        chosen = np.array(routes[name]) == second
        if gate.capped:
            assert np.convolve(chosen.astype(int), np.ones(100), mode="full").max() <= 4
        expected = np.where(chosen[:, None], outs[second][:, :11], outs[first][:, :11])
        np.testing.assert_array_equal(outs[name], expected)
    return outs, times, routes


def field_report(seed, name, sets, *, model=None):
    cal, risk, test = sets
    if model is None:
        model = Partial.fit(*cal)
    prob = model.predict(*risk[:3])
    model.cutoff, bounds = partial_certificate(prob, risk[3])
    p = model.predict(*test[:3])
    y = test[3]
    counts = {}
    for tag, cut in (("diagnostic90", 0.9), ("diagnostic95", 0.95), ("certified", model.cutoff)):
        use = p >= cut
        counts[tag] = dict(
            fields=int(use.sum()),
            errors=int((use & ~y).sum()),
            dossiers=int(use.any(1).sum()),
            bad=int((use & ~y).any(1).sum()),
            per_field=use.sum(0).tolist(),
            wrong=(use & ~y).sum(0).tolist(),
        )
    print(
        json.dumps(
            dict(
                seed=seed,
                partial=name,
                brier=float(np.mean((p - y) ** 2)),
                cutoff=model.cutoff,
                bounds=bounds,
                **counts,
            )
        ),
        flush=True,
    )
    return dict(weights=model.weights.tolist(), cutoff=model.cutoff)


def qualify(seed, svc, items, parts, records):
    outputs, _, _ = svc.run(items["cal"], BASE)
    y, d = labels(parts["cal"], svc.ds)
    gates = {
        name: Gain.fit(outputs[first], outputs["fix"], d, y, capped)
        for name, (first, capped) in CASCADE.items()
    }
    dispatch(svc, gates)
    results = {a: [] for a in ARMS}
    for split in ("cal", "risk", "test"):
        outs, times, routes = checked(svc, items[split], check=split == "test")
        y, domain = labels(parts[split], svc.ds)
        for arm, out in outs.items():
            results[arm].append((*calibration_inputs(out), domain, out[:, :5] == y))
    params = {}
    for arm in ARMS:
        hits, params[arm] = evaluate(seed, arm, results[arm], times[arm], routes[arm])
        records[arm].append(hits)
        params[arm]["partial"] = field_report(seed, arm, results[arm])
        if arm in CASCADE:
            first = CASCADE[arm][0]
            before = results[first][-1][-1].all(1)
            use = np.array(routes[arm]) == "fix"
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        route=arm,
                        calls=int(use.sum()),
                        threshold=gates[arm].threshold,
                        gained=int((~before & hits.astype(bool)).sum()),
                        lost=int((before & ~hits.astype(bool)).sum()),
                        p95_refined=float(np.percentile(np.array(times[arm])[use], 95))
                        if use.any()
                        else None,
                    )
                ),
                flush=True,
            )
    return dict(
        tasks=list(svc.ds),
        models=params,
        gates={
            name: dict(weights=g.weights.tolist(), threshold=g.threshold, capped=g.capped)
            for name, g in gates.items()
        },
    )


def replay(seed, svc, items, parts, state, *, restore_policy=None):
    assert state["tasks"] == list(svc.ds)
    dispatch(
        svc,
        {
            k: Gain(np.array(v["weights"]), v["threshold"], v["capped"])
            for k, v in state["gates"].items()
        },
    )
    fitted = {
        k: (
            Hierarchy(np.array(v["field"]), np.array(v["joint"])),
            v["threshold"],
            Partial(np.array(v["partial"]["weights"]), v["partial"]["cutoff"]),
        )
        for k, v in state["models"].items()
    }
    if restore_policy is not None:
        for name, config in state["models"].items():
            fitted[name] = restore_policy(config, fitted[name])
    prev, _, dispatches = checked(svc, items["test"])
    outputs, cost, routes = svc.run(items["test"], svc.experiment.arms, live=True, fitted=fitted)
    domain = labels(parts["test"], svc.ds)[1]
    accepted, emitted, details = {}, {}, {}
    for a, out in outputs.items():
        assert dispatches[a] == routes[a]
        np.testing.assert_array_equal(prev[a][:, :5], out[:, :5])
        np.testing.assert_allclose(prev[a][:, 5:], out[:, 5:-7], atol=1e-5, rtol=1e-5)
        raw = out[:, :-7].astype(prev[a].dtype)
        inputs = (*calibration_inputs(raw), domain)
        h, cut, field = fitted[a]
        _, score = h.predict(*inputs)
        np.testing.assert_allclose(score, out[:, -7], atol=1e-6)
        np.testing.assert_array_equal(score >= cut, out[:, -6].astype(bool))
        np.testing.assert_array_equal(field.emit(raw[:, :5], field.predict(*inputs)), out[:, -5:])
        accepted[a] = int(out[:, -6].sum())
        emitted[a] = int((out[:, -5:] >= 0).sum())
        if a in svc.experiment.refinement:
            use = np.array(routes[a]) == "fix"
            details[a] = dict(
                calls=int(use.sum()),
                p99=float(np.percentile(cost[a], 99)),
                slow=float(np.percentile(np.array(cost[a])[use], 95)) if use.any() else None,
            )
    print(
        json.dumps(
            dict(
                seed=seed,
                full={a: np.percentile(v, [50, 95]).tolist() for a, v in cost.items()},
                accepted=accepted,
                emitted=emitted,
                details=details,
            )
        ),
        flush=True,
    )
    for split in ("noise", "shift"):
        rows = parts[split]
        data = pack(rows, batches(rows, load(DEST / f"{split}.pt")), svc.ds)
        preds, _, _ = checked(svc, data)
        y, _ = labels(rows, svc.ds)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    split=split,
                    n=len(rows),
                    hits={a: int((out[:, :5] == y).all(1).sum()) for a, out in preds.items()},
                )
            ),
            flush=True,
        )


@torch.no_grad()
def inputs(folder):
    parts = partitions(folder)
    ds, packed = prepare(folder)
    items = {
        s: pack(parts[s], batches(parts[s], load(DEST / f"{s}.pt")), ds) for s in ("cal", "risk")
    }
    vec, ids = load(DEST / "test.pt")
    items["test"] = pack(
        parts["test"],
        [(t, dict(b, vec=vec[i : i + 1], grams=ids[i : i + 1])) for i, (t, b) in enumerate(packed)],
        ds,
    )
    return parts, ds, items


@torch.no_grad()
def main(folder, frozen, compare_joint=False):
    parts, ds, items = inputs(folder)
    records = {a: [] for a in ARMS}
    for seed in SEEDS:
        path = ROOT / f"policy-{seed}.json"
        svc = service(seed, ds, items["test"])
        if frozen:
            state = json.loads(path.read_text(encoding="utf8"))
            replay(seed, svc, items, parts, state)
            if compare_joint:
                # The previous benchmark only applied the joint abstention policy.
                replay_joint(svc, items["test"], {"calibration": state["models"]}, seed)
        else:
            state = qualify(seed, svc, items, parts, records)
            path.write_text(json.dumps(state), encoding="utf8")
        del svc
    if not frozen:
        paired_intervals(records, PAIRS, ds, parts["test"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--replay" in sys.argv[2:], "--compare-joint" in sys.argv[2:])
