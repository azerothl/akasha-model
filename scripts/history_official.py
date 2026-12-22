"""Evaluate cached E5, E5 with memory and native fusion in interleaved CUDA graphs."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import SEEDS, components, partitions
from history_fit import ARMS, DEST, features, memory
from history_fit import inputs as texts
from horizon_official import build
from latent_fit import load
from latent_latency import Replay, prepare
from suffix_fit import restore

from akasha_model.history_fusion import Fusion, NativeStudent, trigrams
from akasha_model.latent_joint import evidence
from akasha_model.risk_bound import certificate

NAMES = ("v0", "joint", "suffix", *ARMS)


def make(arm, d, suffix, w, v, m, mem, native, heads):
    if arm in ("v0", "joint"):
        return build(arm, v, m, d, w, None)

    def predict(b):
        p, z, c = evidence(m, b)
        scores = suffix(p, z, c, d.scores(p) + w * d.bias)
        if arm in heads:
            x = features(arm, mem, native, b.get("vec"), b.get("grams"))
            scores = heads[arm](x, scores)
        mass, idx = scores.softmax(1).max(1)
        return torch.cat((d.options[idx].float(), mass[:, None]), 1)

    return predict


def batches(rows, vectors):
    from latent_latency import attach, chunks, inputs

    v, x = vectors
    for i, b in enumerate(attach(chunks(rows, 1, 1), rows, 1, 1)):
        item = inputs(b)
        for k in ("input_ids", "attention_mask"):
            item[k] = torch.nn.functional.pad(item[k], (0, 384 - item[k].shape[1]))
        yield rows[i]["workflow"], dict(item, vec=v[i : i + 1], grams=x[i : i + 1])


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
    payloads = []
    for i, (task, b) in enumerate(packed):
        v = dict(b, vec=vec[i : i + 1])
        x = dict(b, grams=ids[i : i + 1])
        payloads.append((task, {a: x if a == "native" else v if a in ARMS else b for a in NAMES}))
    records = {a: [] for a in NAMES}
    for seed in SEEDS:
        v, m, _, old, _ = components(seed)
        suffix = restore(seed, ds)
        mem = memory(seed, ds)
        native = NativeStudent().cuda().eval()
        native.load_state_dict(load(DEST / f"student-{seed}.pt"))
        calls = {}
        for task, d in ds.items():
            heads = {}
            for arm in ARMS:
                state = load(DEST / f"{arm}-{task}-{seed}.pt")
                head = Fusion(d.options, len(state["mean"])).cuda().eval()
                head.load_state_dict(state)
                torch.testing.assert_close(head.options, d.options)
                heads[arm] = head
            sample = next(b for t, b in payloads if task == t)
            for a in NAMES:
                fn = make(a, d, suffix[task], old["weight"], v, m, mem, native, heads)
                calls[task, a] = (fn, Replay(fn, sample[a]))
        bounds = {}
        for a in NAMES:
            out = torch.cat([calls[t, a][0](b).cpu() for t, b in risk])
            bounds[a] = certificate(
                out[:, 5], (out[:, :5] != labels["risk"]).any(1), (0.0, 0.1, 0.25, 0.5)
            )
        for t, b in payloads:
            for a in NAMES:
                fn, g = calls[t, a]
                torch.testing.assert_close(fn(b[a]).cpu(), g(b[a]), atol=1e-5, rtol=1e-5)
        times = {a: [] for a in NAMES}
        outputs = {a: [] for a in NAMES}
        for i in range(-32, len(payloads)):
            t, b = payloads[i]
            offset = i % len(NAMES)
            for a in NAMES[offset:] + NAMES[:offset]:
                start = perf_counter()
                out = calls[t, a][1](b[a])
                dt = (perf_counter() - start) * 1000
                if i >= 0:
                    times[a].append(dt)
                    outputs[a].append(out)
        for a in NAMES:
            out = torch.cat(outputs[a])
            good = out[:, :5] == labels["test"]
            hits = good.all(1)
            records[a].append(hits.float().numpy())
            by_task = {t: int(hits[[s == t for s, _ in payloads]].sum()) for t in ds}
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=a,
                        hits=int(hits.sum()),
                        fields=int(good.sum()),
                        tasks=by_task,
                        brier=float((out[:, 5] - hits.float()).square().mean()),
                        bound=bounds[a],
                        ms=np.percentile(times[a], [50, 95]).tolist(),
                    )
                ),
                flush=True,
            )
        if seed == SEEDS[0]:
            end = []
            for i in range(-32, len(payloads)):
                t, b = payloads[i]
                start = perf_counter()
                grams = torch.tensor(
                    [[trigrams(s) for s in texts([parts["test"][i]])]], device="cuda"
                )
                out = calls[t, "native"][1](dict(b["native"], grams=grams))
                dt = (perf_counter() - start) * 1000
                if i >= 0:
                    torch.testing.assert_close(out, outputs["native"][i])
                    end.append(dt)
            print(
                json.dumps(dict(with_extra_packing=np.percentile(end, [50, 95]).tolist())),
                flush=True,
            )
    for a, base in [
        ("plain", "suffix"),
        ("fusion", "suffix"),
        ("native", "suffix"),
        ("fusion", "plain"),
    ]:
        delta = np.array(records[a]) - np.array(records[base])
        rng = np.random.default_rng(128)
        samples = []
        for t in ds:
            values = delta.mean(0)[[s == t for s, _ in payloads]]
            samples.append(rng.choice(values, (10000, len(values))).sum(1))
        print(
            json.dumps(
                dict(
                    paired=[a, base],
                    wins=int((delta > 0).sum()),
                    losses=int((delta < 0).sum()),
                    ci=np.percentile(sum(samples) * 100 / len(payloads), [2.5, 97.5]).tolist(),
                )
            )
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
