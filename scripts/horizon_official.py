"""Dispatch to one CUDA graph per schema. Calibrate on separate dossiers."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import SEEDS, attach, chunks, components, inputs, partitions
from latent_latency import Replay, prepare
from torch.nn import functional as F
from transition_fit import DEST, official_inputs, restore_step

from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence
from akasha_model.risk_bound import certificate
from akasha_model.semantic_world import SharedWorld

ARMS = ("v0", "joint", "step")


def build(name, v, m, d, w, net):
    def forward(b):
        if name == "v0":
            p = predict(v, b).softmax(-1)
            p = F.pad(p, (0, 5 - p.shape[-1])).reshape(-1, 5, 5)
            scores = d.scores(p)
        elif name == "joint":
            p = m.filter(b)[0].softmax(-1)
            p = F.pad(p, (0, 5 - p.shape[-1])).reshape(-1, 5, 5)
            scores = d.scores(p) + w * d.bias
        elif isinstance(net, SharedWorld):
            p, z, c = evidence(m, b)
            scores = net.score(name, z, c, d.scores(p) + w * d.bias, d.options)
        else:
            scores = net(*official_inputs(evidence(m, b), d, w), d.options)[0]
        mass, idx = scores.softmax(1).max(1)
        return torch.cat((d.options[idx].float(), mass[:, None]), 1)

    return forward


def evaluate(rows, fn):
    pred = torch.cat([fn(inputs(b)) for b in attach(chunks(rows, 8, 1), rows, 8, 1)])
    y = torch.tensor([[q["label"] for q in r["questions"]] for r in rows], device="cuda")
    return pred[:, 5], pred[:, :5] != y


@torch.inference_mode()
def run(folder, semantic=False, compact=False, structured=False, suffix=False, orders=False):
    parts = partitions(folder)
    ds, packed = prepare(folder)
    y = torch.tensor([[q["label"] for q in r["questions"]] for r in parts["test"]])
    for seed in SEEDS:
        v, m, _, old, _ = components(seed)
        extra = {}
        if semantic:
            for tag in ("official", "joint", "contrast"):
                model = SharedWorld(ds).cuda()
                model.load_state_dict(
                    torch.load(
                        Path("runs/semantic") / f"{tag}-{seed}.pt",
                        weights_only=True,
                        map_location="cuda",
                    )
                )
                extra["adapter_" + tag] = model.eval()
        if compact:
            from akasha_model.compact_world import SplitWorld

            model = SplitWorld(ds).cuda()
            model.load_state_dict(
                torch.load(
                    Path("runs/compact") / f"split-{seed}.pt",
                    weights_only=True,
                    map_location="cuda",
                )
            )
            extra["split"] = model.eval()
        if structured:
            from tuple_fit import features, restore

            energies = restore(seed, ds)
        arms = (*ARMS, *extra, *(("energy", "calibrated") if structured else ()))
        if suffix:
            from suffix_fit import restore as restore_suffix

            suffixes = restore_suffix(seed, ds)
            arms = (*arms, "suffix")
        if orders:
            from orders_fit import restore as restore_orders

            ensemble = restore_orders(seed, ds)
            arms = (*arms, "orders", "domain")
        risks = {k: [] for k in arms}
        calls = {}
        selected = {}
        cal = []
        for task, d in ds.items():
            net = restore_step(DEST / f"{task}-{seed}.pt")
            fns = {name: build(name, v, m, d, old["weight"], net) for name in ARMS}
            for tag, adapter in extra.items():
                fns[tag] = build(task, v, m, d, old["weight"], adapter)
            if structured:

                def scoring(
                    b,
                    d=d,
                    net=energies[task],
                    split=extra["split"],
                    m=m,
                    w=old["weight"],
                    calibrate=False,
                ):
                    p, z, c = evidence(m, b)
                    h, prior = features(split, d, w, p, z, c)
                    scores = net(p, z, h, prior)
                    mass, idx = scores.softmax(1).max(1)
                    if calibrate:
                        mass = net.confidence(net.diagnostics(p, scores, prior))
                    return torch.cat((d.options[idx].float(), mass[:, None]), 1)

                fns["energy"] = scoring
                fns["calibrated"] = lambda b, fn=scoring: fn(b, calibrate=True)
            if suffix:

                def conditional_fields(b, d=d, net=suffixes[task], m=m, w=old["weight"]):
                    p, z, c = evidence(m, b)
                    scores = net(p, z, c, d.scores(p) + w * d.bias)
                    mass, idx = scores.softmax(1).max(1)
                    return torch.cat((d.options[idx].float(), mass[:, None]), 1)

                fns["suffix"] = conditional_fields
            if orders:

                def all_orders(b, d=d, net=ensemble[task], m=m, w=old["weight"], calibrate=False):
                    p, z, c = evidence(m, b)
                    scores = net(p, z, c, d.scores(p) + w * d.bias)
                    mass, idx = scores.softmax(1).max(1)
                    if calibrate:
                        mass = net.confidence(scores)
                    return torch.cat((d.options[idx].float(), mass[:, None]), 1)

                fns["orders"] = all_orders
                fns["domain"] = lambda b, fn=all_orders: fn(b, calibrate=True)
            rows = [r for r in parts["cal"] if r["workflow"] == task]

            def quality(fn, rows=rows):
                wrong = evaluate(rows, fn)[1]
                return int(wrong.any(1).sum()), int(wrong.sum())

            choice = min(arms, key=lambda k: quality(fns[k]))
            selected[task] = choice
            conf, wrong = evaluate([r for r in parts["risk"] if r["workflow"] == task], fns[choice])
            cal.append((conf, wrong.any(1)))
            for k, fn in fns.items():
                if semantic:
                    mass, miss = evaluate([r for r in parts["risk"] if r["workflow"] == task], fn)
                    risks[k].append((mass, miss.any(1)))
                samples = [b for task_id, b in packed if task_id == task]
                g = Replay(fn, samples[0])
                for b in samples[::10]:
                    torch.testing.assert_close(fn(b).cpu(), g(b), atol=1e-5, rtol=1e-5)
                calls[task, k] = (fn, g)
        # Keep every closure alive so graph parameters retain their addresses.
        for task, b in packed:
            for k in arms:
                fn, g = calls[task, k]
                torch.testing.assert_close(fn(b).cpu(), g(b), atol=1e-5, rtol=1e-5)
        cut, bounds = certificate(
            *(torch.cat(t) for t in zip(*cal, strict=True)), grid=(0.0, 0.1, 0.25, 0.5)
        )
        names = [*arms, "conditional"]
        times = {k: [] for k in names}
        outs = {k: [] for k in names}
        for i in range(-32, len(packed)):
            task, b = packed[i]
            j = i % len(names)
            for name in names[j:] + names[:j]:
                start = perf_counter()
                arm = selected[task] if name == "conditional" else name
                out = calls[task, arm][1](b)
                accepted = out[0, 5].item() >= cut if name == "conditional" else False
                elapsed = (perf_counter() - start) * 1000
                if i >= 0:
                    times[name].append(elapsed)
                    outs[name].append((out, accepted))
        for name in names:
            out, kept = zip(*outs[name], strict=True)
            predictions = torch.cat(out)
            correct = predictions[:, :5] == y
            confidence = predictions[:, 5]
            exact = correct.all(1)
            top = confidence >= 0.5
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=name,
                        bound=certificate(
                            *(torch.cat(t) for t in zip(*risks[name], strict=True)),
                            grid=(0.0, 0.1, 0.25, 0.5),
                        )
                        if semantic and name in risks
                        else None,
                        hits=int(exact.sum()),
                        brier=float((confidence - exact.float()).square().mean()),
                        diagnostic_half=[int(top.sum()), int((top & ~exact).sum())],
                        fields=int(correct.sum()),
                        ms=np.percentile(times[name], [50, 95]).tolist(),
                        routing=[selected, bounds, cut, sum(kept)]
                        if name == "conditional"
                        else None,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--structured", action="store_true")
    parser.add_argument("--suffix", action="store_true")
    parser.add_argument("--orders", action="store_true")
    args = parser.parse_args()
    args.suffix = args.suffix or args.orders
    args.structured = args.structured or args.suffix
    run(
        args.folder,
        args.semantic or args.compact or args.structured,
        args.compact or args.structured,
        args.structured,
        args.suffix,
        args.orders,
    )
