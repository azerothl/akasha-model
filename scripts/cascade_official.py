"""Paired official qualification for contextual distillation and pre-encoding dispatch."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import SEEDS, components, partitions
from cascade_fit import ROOT, restore_student
from delta_fit import contexts, heads, student
from delta_latency import LocalEncoder
from delta_official import graph_fn, route
from episode_audit import tuple_index
from history_fit import DEST, features, memory, segments
from history_official import batches
from horizon_official import build
from latent_fit import load
from latent_latency import Replay, prepare
from suffix_fit import restore

from akasha_model.cascade_gate import Gate, descriptors
from akasha_model.delta_memory import temporal
from akasha_model.history_fusion import pack_trigrams
from akasha_model.risk_bound import certificate

BASE = ("v0", "plain", "fusion", "decision", "context", "temporal")
ROUTES = {
    "cascade": "decision",
    "cascade_time": "temporal",
    "cascade_context": "context",
    "sparse": "decision",
}
ARMS = (*BASE, "adaptive", *ROUTES)


def describe(r, texts, ds):
    return descriptors(texts, r["workflow"], ds, temporal(r["context"]))


def fit_policy(rows, data, ds, readers, mem, students):
    policy = {}
    x = []
    targets = {k: [] for k in ROUTES}
    for t, (ix, vec, ids, prior) in data.items():
        head = readers[t]
        opts = ds[t].options
        y = torch.tensor([[q["label"] for q in rows[i]["questions"]] for i in ix], device="cuda")
        labels = tuple_index(y, opts)
        valid = torch.tensor([temporal(rows[i]["context"]) for i in ix], device="cuda")

        def logp(kind, v, head=head, prior=prior, labels=labels):
            score = head[kind](features(kind, mem, None, v, None), prior)
            return score.log_softmax(1).gather(1, labels[:, None]).flatten()

        plain = logp("plain", vec)
        fusion = logp("fusion", vec)
        use = bool(valid.sum() >= 5 and (fusion - plain)[valid].sum() > 0.01 * (valid.sum() + 5))
        policy["adaptive", t] = use
        teacher = torch.where(valid, fusion, plain) if use else plain
        for arm, k in ROUTES.items():
            targets[arm].extend((teacher - logp("plain", students[k](ids))).tolist())
        x.extend(describe(rows[i], segments(rows[i]), ds) for i in ix)
    gates = {a: Gate.fit(x, g, budget=0.02 if a == "sparse" else 0.20) for a, g in targets.items()}
    return policy, gates


def pick(arm, r, x, policy, gates):
    if arm in BASE:
        return arm
    if arm in ROUTES and not gates[arm].use_e5(x):
        return ROUTES[arm]
    return route("adaptive", r, policy)


def report_latency(calls, items, policy, gates, ds, ids, seed):
    encoder = LocalEncoder()
    page = torch.empty_like(ids[:1], device="cpu", pin_memory=True)
    view = page[0].numpy()
    device = torch.empty_like(ids[:1])
    arms = ("v0", "adaptive", "decision", "context", "temporal", *ROUTES)
    times = {a: [] for a in arms}
    diffs = {a: 0 for a in arms}
    for i in range(-32, len(items)):
        t, b, r, x = items[i]
        for j in range(len(arms)):
            arm = arms[(i + j) % len(arms)]
            start = perf_counter()
            if arm == "v0":
                a = arm
                data = b[a]
            else:
                strings = segments(r)
                desc = describe(r, strings, ds) if arm in ROUTES else None
                a = pick(arm, r, desc, policy, gates)
                if a in ("plain", "fusion"):
                    data = dict(b[a], vec=encoder(strings, 160)[None])
                else:
                    pack_trigrams(strings, view)
                    data = dict(b[a], grams=device.copy_(page, non_blocking=True))
            out = calls[t, a][1](data)
            elapsed = 1000 * (perf_counter() - start)
            if i >= 0:
                times[arm].append(elapsed)
                assert a == pick(arm, r, x, policy, gates)
                reference = calls[t, a][1](b[a])
                diffs[arm] += int(not torch.equal(out[:, :5], reference[:, :5]))
    print(
        json.dumps(
            dict(
                seed=seed,
                live={a: np.percentile(v, [50, 95]).tolist() for a, v in times.items()},
                differences=diffs,
            )
        ),
        flush=True,
    )


def audit(seed, parts, ds, suffix, w, mem, readers, students, policy, gates):
    for split in ("noise", "shift"):
        rows = parts[split]
        hits = dict.fromkeys(ARMS[1:], 0)
        for t, (ix, vec, ids, prior) in contexts(seed, split, parts, ds, suffix, w).items():
            y = torch.tensor(
                [[q["label"] for q in rows[i]["questions"]] for i in ix], device="cuda"
            )
            pred = {}
            for a in BASE[1:]:
                kind = "fusion" if a == "fusion" else "plain"
                v = vec if a in ("plain", "fusion") else students[a](ids)
                score = readers[t][kind](features(kind, mem, None, v, None), prior)
                pred[a] = ds[t].options[score.argmax(1)]
            desc = [describe(rows[i], segments(rows[i]), ds) for i in ix]
            for arm in hits:
                p = torch.stack(
                    [pred[pick(arm, rows[i], desc[j], policy, gates)][j] for j, i in enumerate(ix)]
                )
                hits[arm] += int((p == y).all(1).sum())
        print(json.dumps(dict(seed=seed, split=split, n=len(rows), hits=hits)), flush=True)


@torch.inference_mode()
def run(folder, live_only=False):
    parts = partitions(folder)
    ds, packed = prepare(folder)
    vec, ids = load(DEST / "test.pt")
    labels = {
        k: torch.tensor([[q["label"] for q in r["questions"]] for r in parts[k]])
        for k in ("risk", "test")
    }
    risk = [
        (t, b, r, describe(r, segments(r), ds))
        for (t, b), r in zip(
            batches(parts["risk"], load(DEST / "risk.pt")), parts["risk"], strict=True
        )
    ]
    items = []
    for i, (t, b) in enumerate(packed):
        r = parts["test"][i]
        teacher = dict(b, vec=vec[i : i + 1])
        native = dict(b, grams=ids[i : i + 1])
        payload = {
            a: b if a == "v0" else teacher if a in ("plain", "fusion") else native for a in BASE
        }
        items.append((t, payload, r, describe(r, segments(r), ds)))
    records = {a: [] for a in ARMS}
    for seed in SEEDS:
        v, m, _, old, _ = components(seed)
        suffix = restore(seed, ds)
        w = old["weight"]
        mem = memory(seed, ds)
        readers = heads(seed, ds)
        students = {
            "decision": student(seed, "decision"),
            "old": None,
            **{a: restore_student(seed, a) for a in ("context", "temporal")},
        }
        policy, gates = fit_policy(
            parts["cal"], contexts(seed, "cal", parts, ds, suffix, w), ds, readers, mem, students
        )
        artifact = dict(
            tasks=list(ds),
            policy={t: policy["adaptive", t] for t in ds},
            gates={
                name: dict(
                    weight=gate.weight.tolist(), intercept=gate.intercept, cutoff=gate.cutoff
                )
                for name, gate in gates.items()
            },
        )
        (ROOT / f"route-{seed}.json").write_text(json.dumps(artifact), encoding="utf8")
        audit(seed, parts, ds, suffix, w, mem, readers, students, policy, gates)
        calls = {}
        for t, d in ds.items():
            sample = next(b for task, b, _, _ in items if task == t)
            for a in BASE:
                fn = (
                    build(a, v, m, d, w, None)
                    if a == "v0"
                    else graph_fn(a, d, suffix[t], w, m, readers[t], mem, students)
                )
                calls[t, a] = fn, Replay(fn, sample[a])
        if live_only:
            report_latency(calls, items, policy, gates, ds, ids, seed)
            continue
        bounds = {}
        for arm in ARMS:
            out = torch.cat([calls[t, pick(arm, r, x, policy, gates)][1](b) for t, b, r, x in risk])
            bounds[arm] = certificate(
                out[:, 5], (out[:, :5] != labels["risk"]).any(1), (0.0, 0.1, 0.25, 0.5)
            )
        for t, b, _, _ in items:
            for a in BASE:
                fn, g = calls[t, a]
                torch.testing.assert_close(fn(b[a]).cpu(), g(b[a]), atol=1e-5, rtol=1e-5)
        times = {a: [] for a in ARMS}
        outputs = {a: [] for a in ARMS}
        for i in range(-32, len(items)):
            t, b, r, x = items[i]
            offset = i % len(ARMS)
            for name in ARMS[offset:] + ARMS[:offset]:
                start = perf_counter()
                a = pick(name, r, x, policy, gates)
                out = calls[t, a][1](b[a])
                elapsed = (perf_counter() - start) * 1000
                if i >= 0:
                    outputs[name].append(out)
                    times[name].append(elapsed)
        for a in ARMS:
            out = torch.cat(outputs[a])
            good = out[:, :5] == labels["test"]
            hits = good.all(1)
            records[a].append(hits.float().numpy())
            routes = [pick(a, r, x, policy, gates) for _, _, r, x in items]
            if a not in BASE:
                torch.testing.assert_close(
                    out, torch.cat([outputs[k][i] for i, k in enumerate(routes)])
                )
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=a,
                        hits=int(hits.sum()),
                        fields=int(good.sum()),
                        brier=float((out[:, 5] - hits.float()).square().mean()),
                        memory=routes.count("fusion"),
                        e5=routes.count("plain") + routes.count("fusion"),
                        threshold=bounds[a][0],
                        bounds=bounds[a][1],
                        ms=np.percentile(times[a], [50, 95]).tolist(),
                    )
                ),
                flush=True,
            )
        if seed == SEEDS[0]:
            report_latency(calls, items, policy, gates, ds, ids, seed)
    if live_only:
        return
    for a, base in (
        ("adaptive", "v0"),
        ("context", "decision"),
        ("temporal", "context"),
        ("cascade", "decision"),
        ("cascade_time", "temporal"),
        ("cascade_time", "adaptive"),
        ("cascade_time", "v0"),
        ("sparse", "decision"),
        ("cascade_context", "context"),
    ):
        diff = np.array(records[a]) - np.array(records[base])
        rng = np.random.default_rng(128)
        samples = []
        for t in ds:
            delta = diff.mean(0)[[task == t for task, _, _, _ in items]]
            samples.append(rng.choice(delta, (10000, len(delta))).sum(1))
        print(
            json.dumps(
                dict(
                    pair=[a, base],
                    ci=np.percentile(sum(samples) * 100 / len(items), [2.5, 97.5]).tolist(),
                )
            )
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), live_only="--live-only" in sys.argv[2:])
