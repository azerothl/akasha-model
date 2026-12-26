"""Evaluate the adaptive plan against fixed lookahead, E5 and first action V0."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import components
from compact_fit import NEGATED, encode
from episode_data import SEEDS, Weights, attach, chunks, inputs, load, train
from latent_latency import Replay
from plan_cases import simulate
from semantic_data import OUT, datasets, embed, variants
from semantic_fit import batches, cache
from torch.nn import functional as F

from akasha_model.case_world import PLANS, returns
from akasha_model.compact_world import SplitWorld
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import filtered_evidence
from akasha_model.semantic_world import SharedWorld, permitted
from akasha_model.utility_world import UtilityWorld

DEST = Path("runs/compact")
BUDGETS = (0, 2, 4, 16)


def dispatch(net, h, rank, k, plans):
    out = rank.argmax(1)
    for size in BUDGETS[1:]:
        use = k == size
        if use.any():
            out[use] = net.simulate(h[use], rank[use], plans, size)
    return out


@torch.inference_mode()
def measure(seed, v, m, old, net, rows, host, truth, teacher):
    plans = torch.tensor(PLANS, device="cuda")
    for view, group, vec in zip(("base", "syn", "fr", "es", "neg"), rows, teacher, strict=True):
        ids = encode(group)
        bs = batches(group)
        context = cache(m, bs)[2]
        direct = torch.cat([predict(v, b)[::5] for b in bs]).argmax(1)
        h = net.state(ids, context)
        rank, k = net.route(h, host, plans)
        proposal = rank.argmax(1)
        adaptive = dispatch(net, h, rank, k, plans)
        full = net.simulate(h, rank, plans, 16)

        def contrast(vec, c, flags):
            latent = old.state(vec, c)
            states = old.predict(latent.repeat_interleave(16, 0), plans.repeat(len(c), 1))
            scores = returns(states.sigmoid().reshape(-1, 16, 2, 6))
            return scores.masked_fill(~permitted(flags, plans), -torch.inf).argmax(1)

        previous = contrast(vec, context, host)
        outputs = [direct, previous, proposal, full, adaptive]
        metrics = {}
        for j, name in enumerate(("v0", "contrast", "direct", "full", "adaptive")):
            out = outputs[j]
            metrics[name] = simulate(truth, out // 4, out) if j else simulate(truth, out, None)
            if j:
                assert metrics[name]["harm2"] == 0
        if isinstance(net, UtilityWorld):
            _, old_k = SplitWorld.route(net, h, host, plans)
            old_plan = dispatch(net, h, rank, old_k, plans)
            metrics["heuristic"] = simulate(truth, old_plan // 4, old_plan)
            reward = returns(truth)
            delta = reward.gather(1, adaptive[:, None]) - reward.gather(1, proposal[:, None])
            metrics["changes"] = dict(
                better=int((delta > 0).sum()),
                worse=int((delta < 0).sum()),
                gain=float(delta.mean()),
            )
        print(
            json.dumps(
                dict(
                    seed=seed,
                    view=view,
                    counts=[int((k == i).sum()) for i in BUDGETS],
                    metrics=metrics,
                )
            ),
            flush=True,
        )
        if view in ("base", "fr"):
            timing(view, seed, v, m, net, plans, group, ids, vec, host, contrast, outputs, k)


def pack_cases(group, ids, vec, host):
    packed = []
    for i, b in enumerate(attach(chunks(group, 1, 1), group, 1, 1)):
        data = inputs(b)
        item = {
            key: data[key]
            for key in (
                "input_ids",
                "attention_mask",
                "marker_pos",
                "marker_mask",
                "option_ends",
                "qtype",
                "features",
                "keys",
                "source",
                "links",
            )
        }
        for key in ("input_ids", "attention_mask"):
            item[key] = F.pad(item[key], (0, 384 - item[key].shape[1]))
        packed.append(
            [
                item,
                dict(item, x=vec[i : i + 1], flags=host[i : i + 1]),
                dict(item, x=ids[i : i + 1], flags=host[i : i + 1]),
            ]
        )

    return packed


def timing(view, seed, v, m, net, plans, group, ids, vec, host, contrast, outputs, k):
    packed = pack_cases(group, ids, vec, host)

    def stage(b):
        h = net.state(b["x"], filtered_evidence(m, b))
        rank, budget = net.route(h, b["flags"], plans)
        return torch.cat((h, rank, budget[:, None], rank.argmax(1, keepdim=True)), 1)

    def simulate_stage(t, size):
        return net.simulate(t[:, :10], t[:, 10:26], plans, size)

    def fixed(b):
        return simulate_stage(stage(b), 16)

    graphs = [
        Replay(lambda b: predict(v, b)[0].argmax(), packed[0][0]),
        Replay(lambda b: contrast(b["x"], filtered_evidence(m, b), b["flags"]), packed[0][1]),
        Replay(stage, packed[0][2]),
        Replay(fixed, packed[0][2]),
    ]
    # Read the budget and proposal on the host. The next graph reads the resident latent.
    state = {"state": graphs[2].output}
    follow = {
        size: Replay(lambda b, n=size: simulate_stage(b["state"], n), state) for size in BUDGETS[1:]
    }
    times = [[] for _ in range(5)]
    expected = torch.stack(outputs + [k]).cpu()
    for i in range(-32, len(group)):
        for offset in range(5):
            j = (offset + i) % 5
            start = perf_counter()
            result = graphs[2 if j == 4 else j](packed[i][min(2, j)])
            if j in (2, 4):
                size = int(result[0, -2])
                out = follow[size](state).item() if j == 4 and size else int(result[0, -1])
            else:
                out = result.item()
            elapsed = (perf_counter() - start) * 1000
            if i >= 0:
                assert out == expected[j, i].item(), (j, i, out, expected[j, i])
                if j in (2, 4):
                    assert size == expected[-1, i].item()
                times[j].append(elapsed)
    print(
        json.dumps(
            dict(timed=view, seed=seed, ms=np.percentile(times, [50, 95], axis=1).T.tolist())
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--utility", action="store_true")
    parser.add_argument("--preserve", action="store_true")
    args = parser.parse_args()
    records = []
    rows, _, test, z = datasets(records)
    host = torch.tensor(records, device="cuda")
    training = [variants(rows, i) for i in range(4)]
    vb = chunks([r for group in zip(*training, strict=True) for r in group], 48, 1)
    groups = [variants(test, i) for i in (0, 4, 5, 6)] + [variants(test, 7, NEGATED)]
    vectors = embed(NEGATED)
    negative = torch.stack(
        [
            torch.stack(
                [vectors[w] for w in r["context"]["utterance"].split(". ", 1)[1].split(" / ")]
            )
            for r in groups[-1]
        ]
    )
    teacher = [*load(OUT / "phrases.pt")[1], negative]
    for seed in SEEDS:
        v, m, _, _, tasks = components(seed)
        v.set_temperature(torch.ones(3))
        torch.manual_seed(seed)
        train(v.train(), vb.copy(), seed, 240, Weights(coherence=0))
        if args.utility or args.preserve:
            tag = "preserve" if args.preserve else "utility"
            net = UtilityWorld(tasks).cuda().eval()
            net.load_state_dict(load(Path("runs/utility") / f"{tag}-{seed}.pt"))
        else:
            net = SplitWorld(tasks).cuda().eval()
            net.load_state_dict(load(DEST / f"split-{seed}.pt"))
        old = SharedWorld(tasks).cuda().eval()
        old.load_state_dict(load(OUT / f"contrast-{seed}.pt"))
        measure(seed, v.eval(), m, old, net, groups, host, z, teacher)


if __name__ == "__main__":
    main()
