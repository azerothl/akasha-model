"""Paired decisions, selective coverage and actual graph dispatch."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import components
from compact_bench import dispatch, pack_cases
from compact_fit import NEGATED, encode
from episode_data import SEEDS, Weights, chunks, load, train
from latent_latency import Replay
from plan_cases import cases, simulate
from regret_fit import OUT
from semantic_data import VIEWS, datasets, variants
from semantic_fit import batches, cache
from utility_stress import FRESH

from akasha_model.case_world import PLANS, returns
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import filtered_evidence
from akasha_model.regret import RegretWorld, SeparateConflict
from akasha_model.utility_world import UtilityWorld

LIMIT = 0.05


def views():
    records = []
    training, _, rows, y = datasets(records)
    host = torch.tensor(records, device="cuda")
    for name, i in zip(("base", "syn", "fr", "es"), (0, 4, 5, 6), strict=True):
        yield name, variants(rows, i), host, y
    yield "neg", variants(rows, 7, NEGATED), host, y
    records = []
    rows, y, _ = cases(("warranty", "reservation"), 517, 24, host=records)
    host = torch.tensor(records, device="cuda")
    for i, words in enumerate(FRESH):
        yield ("fresh_en", "fresh_fr", "fresh_es")[i], variants(rows, 20 + i, words), host, y
    # Change one statement, keeping two clauses familiar. Swap order to test recency.
    for name, link in (("update", " désormais "), ("conflict", " et aussi ")):
        words = tuple(
            FRESH[1][i ^ 1] + link + FRESH[1][i] if i < 2 else VIEWS[0][i] for i in range(6)
        )
        yield name, variants(rows, 31, words), host, y


def stage(net, m, plans, b, previous):
    c = filtered_evidence(m, b)
    if previous:
        h = net.state(b["x"], c)
        rank, k = net.route(h, b["flags"], plans)
        risk = torch.zeros_like(k, dtype=h.dtype)
    else:
        h, conflict, known = net.read_memory(b["x"], c)
        rank, k, risk = net.select(h, b["flags"], plans, conflict, known)
    return torch.cat((h, rank, k[:, None], rank.argmax(1, keepdim=True), risk[:, None]), 1)


def graphs(net, m, plans, item, previous, stage_fn=None):
    head = Replay(
        lambda b: (
            stage(net, m, plans, b, previous) if stage_fn is None else stage_fn(net, m, plans, b)
        ),
        item,
    )
    state = {"s": head.output}
    follow = {
        size: Replay(
            lambda b, n=size: net.simulate(b["s"][:, :10], b["s"][:, 10:26], plans, n), state
        )
        for size in (2, 4, 16)
    }

    def replay(b, selective):
        t = head(b)[0]
        if selective and t[-1].item() > LIMIT:
            return -1
        size = int(t[-3])
        return follow[size](state).item() if size else int(t[-2])

    return replay


def timing(seed, name, v, m, old, net, plans, group, ids, host, reference):
    packed = pack_cases(group, ids, ids, host)
    baseline = Replay(lambda b: predict(v, b)[0].argmax(), packed[0][0])
    before = graphs(old, m, plans, packed[0][2], True)
    after = graphs(net, m, plans, packed[0][2], False)
    times = [[] for _ in range(4)]
    expected = torch.stack(reference).cpu()
    for i in range(-32, len(group)):
        b, _, item = packed[i]
        for offset in range(4):
            j = (offset + i) % 4
            start = perf_counter()
            result = baseline(b).item() if j == 0 else (before if j == 1 else after)(item, j == 3)
            dt = 1000 * (perf_counter() - start)
            if i >= 0:
                assert result == expected[j, i].item(), (j, i, result, expected[j, i])
                times[j].append(dt)
    print(
        json.dumps(
            dict(seed=seed, timed=name, ms=np.percentile(times, [50, 95], axis=1).T.tolist())
        ),
        flush=True,
    )


@torch.inference_mode()
def measure(seed, v, m, old, stable, net):
    plans = torch.tensor(PLANS, device="cuda")
    for name, group, host, y in views():
        ids = encode(group)
        bs = batches(group)
        c = cache(m, bs)[2]
        direct = torch.cat([predict(v, b)[::5] for b in bs]).argmax(1)
        prev_h = old.state(ids, c)
        prev_rank, prev_k = old.route(prev_h, host, plans)
        prev = dispatch(old, prev_h, prev_rank, prev_k, plans)
        base_h, _, _ = stable.read_memory(ids, c, "stable")
        base_rank, base_k = stable.route(base_h, host, plans)
        base = dispatch(old, base_h, base_rank, base_k, plans)
        h, conflict, known = net.read_memory(ids, c)
        rank, k, risk = net.select(h, host, plans, conflict, known)
        _, utility_k = old.route(h, host, plans)
        contrast = dispatch(old, h, rank, utility_k, plans)
        effect = dispatch(net, h, rank, utility_k, plans)
        decision = dispatch(net, h, rank, k, plans)
        keep = risk <= LIMIT
        value = returns(y)
        optimal = value.amax(1)

        def utility(a, value=value):
            return value.gather(1, a[:, None]).flatten()

        wrong = utility(decision) < optimal
        proposal = rank.argmax(1)
        delta = utility(decision) - utility(proposal)
        metrics = {}
        for arm, out in zip(
            ("old", "memory", "contrast", "effect", "immediate", "regret"),
            (prev, base, contrast, effect, proposal, decision),
            strict=True,
        ):
            metrics[arm] = simulate(y, out // 4, out)
            assert not metrics[arm]["harm2"]
        print(
            json.dumps(
                dict(
                    seed=seed,
                    view=name,
                    v0=simulate(y, direct, None),
                    metrics=metrics,
                    counts=[int((k == i).sum()) for i in (0, 2, 4, 16)],
                    kept=int(keep.sum()),
                    errors=int((wrong & keep).sum()),
                    better=int((delta > 0).sum()),
                    worse=int((delta < 0).sum()),
                    conflicts=int((conflict > 0.5).sum()),
                )
            ),
            flush=True,
        )
        if name in ("base", "fr", "update"):
            timing(
                seed,
                name,
                v,
                m,
                old,
                net,
                plans,
                group,
                ids,
                host,
                [direct, prev, decision, decision.masked_fill(~keep, -1)],
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--separate", action="store_true")
    args = parser.parse_args()
    cls = SeparateConflict if args.separate else RegretWorld
    tag = "separate" if args.separate else "regret"
    rows, _, _, _ = datasets()
    training = [variants(rows, i) for i in range(4)]
    vb = chunks([r for group in zip(*training, strict=True) for r in group], 48, 1)
    for seed in SEEDS:
        v, m, _, _, tasks = components(seed)
        v.set_temperature(torch.ones(3))
        torch.manual_seed(seed)
        train(v.train(), vb.copy(), seed, 240, Weights(coherence=0))
        old = UtilityWorld(tasks).cuda().eval()
        old.load_state_dict(load(Path("runs/utility") / f"utility-{seed}.pt"))
        net = cls(tasks).cuda().eval()
        net.load_state_dict(load(OUT / f"{tag}-{seed}.pt"))
        stable = cls(tasks).cuda().eval()
        stable.load_state_dict(net.state_dict())
        stable.encoder.load_state_dict(old.encoder.state_dict())
        measure(seed, v.eval(), m, old, stable, net)


if __name__ == "__main__":
    main()
