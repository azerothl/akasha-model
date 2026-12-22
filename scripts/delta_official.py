"""Interleaved CUDA replay with host-side memory dispatch, paired with V0."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import SEEDS, components, partitions
from delta_fit import contexts, heads, student
from episode_audit import tuple_index
from history_fit import DEST, features, memory
from history_official import batches, make
from latent_fit import load
from latent_latency import Replay, prepare
from suffix_fit import restore

from akasha_model.delta_memory import temporal
from akasha_model.latent_joint import evidence
from akasha_model.risk_bound import certificate

BASE = ("v0", "suffix", "plain", "fusion", "native", "control", "decision", "decision_memory")
ARMS = (*BASE, "events", "adaptive", "adaptive_native")


def route(name, row, policy):
    if name not in ("events", "adaptive", "adaptive_native"):
        return name
    use = temporal(row["context"]) and (name == "events" or policy[name, row["workflow"]])
    if name == "adaptive_native":
        return "decision_memory" if use else "decision"
    return "fusion" if use else "plain"


def residual(name, reader, mem, students, vec, ids, prior):
    if name in ("plain", "fusion"):
        kind = name
    elif name == "native":
        kind = "native"
    else:
        kind = "fusion" if name == "decision_memory" else "plain"
        vec = students[name.split("_")[0]](ids)
    x = features(kind, mem, students["old"], vec, ids)
    return reader[kind](x, prior)


def graph_fn(name, d, suffix, w, m, reader, mem, students):
    def forward(b):
        p, z, c = evidence(m, b)
        prior = suffix(p, z, c, d.scores(p) + w * d.bias)
        scores = residual(name, reader, mem, students, b.get("vec"), b.get("grams"), prior)
        prob, idx = scores.softmax(1).max(1)
        return torch.cat((d.options[idx].float(), prob[:, None]), 1)

    return forward


def analyze(parts, ds, seed, suffix, w, readers, mem, students):
    policy = {}
    for split in ("cal", "noise", "shift"):
        data = contexts(seed, split, parts, ds, suffix, w)
        rows = parts[split]
        hits = dict.fromkeys(ARMS[1:], 0)
        for t, (ix, vec, ids, prior) in data.items():
            opts = ds[t].options
            y = torch.tensor(
                [[q["label"] for q in rows[i]["questions"]] for i in ix], device="cuda"
            )
            logits = {"suffix": prior}
            for a in BASE[2:]:
                logits[a] = residual(a, readers[t], mem, students, vec, ids, prior)
            if split == "cal":
                target = tuple_index(y, opts)
                valid = torch.tensor([temporal(rows[i]["context"]) for i in ix], device="cuda")
                for name, base, extra in (
                    ("adaptive", "plain", "fusion"),
                    ("adaptive_native", "decision", "decision_memory"),
                ):
                    diff = (
                        (logits[extra].log_softmax(1) - logits[base].log_softmax(1))
                        .gather(1, target[:, None])
                        .flatten()
                    )
                    # Require evidence for reduced validation log loss after shrinkage.
                    policy[name, t] = bool(
                        valid.sum() >= 5 and diff[valid].sum() > 0.01 * (valid.sum() + 5)
                    )
                continue
            preds = {a: opts[z.argmax(1)] for a, z in logits.items()}
            for a in hits:
                pred = (
                    preds[a]
                    if a in preds
                    else torch.stack(
                        [preds[route(a, rows[i], policy)][j] for j, i in enumerate(ix)]
                    )
                )
                hits[a] += int((pred == y).all(1).sum())
        if split != "cal":
            print(json.dumps(dict(seed=seed, split=split, n=len(rows), hits=hits)), flush=True)
    return policy


def payload(b, vec, ids):
    vectors = dict(b, vec=vec)
    grams = dict(b, grams=ids)
    return {a: b if a in BASE[:2] else vectors if a in ("plain", "fusion") else grams for a in BASE}


@torch.inference_mode()
def run(folder):
    parts = partitions(folder)
    ds, packed = prepare(folder)
    vec, ids = load(DEST / "test.pt")
    labels = {
        k: torch.tensor([[q["label"] for q in r["questions"]] for r in parts[k]])
        for k in ("risk", "test")
    }
    risk = list(batches(parts["risk"], load(DEST / "risk.pt")))
    items = [
        (t, payload(b, vec[i : i + 1], ids[i : i + 1]), parts["test"][i])
        for i, (t, b) in enumerate(packed)
    ]
    records = {a: [] for a in ARMS}
    for seed in SEEDS:
        v, m, _, old, _ = components(seed)
        suffix = restore(seed, ds)
        mem = memory(seed, ds)
        readers = heads(seed, ds)
        students = {k: student(seed, k) for k in ("old", "decision", "control")}
        w = old["weight"]
        policy = analyze(parts, ds, seed, suffix, w, readers, mem, students)
        calls = {}
        for t, d in ds.items():
            sample = next(b for task, b, _ in items if task == t)
            for a in BASE:
                fn = (
                    make(a, d, suffix[t], w, v, m, mem, None, {})
                    if a in BASE[:2]
                    else graph_fn(a, d, suffix[t], w, m, readers[t], mem, students)
                )
                calls[t, a] = fn, Replay(fn, sample[a])
        bounds = {}
        for a in ARMS:
            out = torch.cat(
                [
                    calls[t, route(a, r, policy)][1](b)
                    for (t, b), r in zip(risk, parts["risk"], strict=True)
                ]
            )
            bounds[a] = certificate(
                out[:, 5], (out[:, :5] != labels["risk"]).any(1), (0.0, 0.1, 0.25, 0.5)
            )
        for t, b, _ in items:
            for a in BASE:
                fn, g = calls[t, a]
                torch.testing.assert_close(fn(b[a]).cpu(), g(b[a]), atol=1e-5, rtol=1e-5)
        times = {a: [] for a in ARMS}
        outputs = {a: [] for a in ARMS}
        for i in range(-32, len(items)):
            t, b, r = items[i]
            offset = i % len(ARMS)
            for name in ARMS[offset:] + ARMS[:offset]:
                start = perf_counter()
                a = route(name, r, policy)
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
            routes = [route(a, r, policy) for _, _, r in items]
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
                        memory=sum(k in ("fusion", "decision_memory", "native") for k in routes),
                        threshold=bounds[a][0],
                        bounds=bounds[a][1],
                        ms=np.percentile(times[a], [50, 95]).tolist(),
                    )
                ),
                flush=True,
            )
    for a, base in (
        ("plain", "v0"),
        ("adaptive", "plain"),
        ("events", "plain"),
        ("decision", "control"),
        ("decision", "plain"),
        ("adaptive_native", "v0"),
        ("adaptive_native", "decision"),
    ):
        diff = np.array(records[a]) - np.array(records[base])
        rng = np.random.default_rng(128)
        samples = []
        for t in ds:
            delta = diff.mean(0)[[task == t for task, _, _ in items]]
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
    run(Path(sys.argv[1]))
