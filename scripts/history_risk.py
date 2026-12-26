"""Train, certify, and independently test a selective history readout."""

import json
from time import perf_counter

import numpy as np
import torch
from adaptive_official import components
from compact_bench import dispatch, pack_cases
from compact_fit import encode
from episode_audit import logistic
from episode_data import SEEDS, Weights, chunks, load, train
from event_bench import event_stage
from event_data import clauses, pack, vectors
from history_cases import generate
from history_fit import DEST, memory
from latent_latency import Replay
from regret_bench import graphs
from semantic_data import datasets, variants
from semantic_fit import batches, cache

from akasha_model.case_world import PLANS, returns
from akasha_model.history_fusion import NativeStudent, trigrams
from akasha_model.hybrid_bench import predict
from akasha_model.risk_bound import certificate

ARMS = ("naive", "teacher", "native")


def keys(rows):
    return torch.tensor(
        [[trigrams(event[0], 64) for event in row] for row in clauses(rows)], device="cuda"
    )


def native_events(student, t):
    v = student(t)
    return torch.stack((v, torch.zeros_like(v), v), 2)


def native_stage(net, m, plans, b, student):
    data = dict(b, events=native_events(student, b["tokens"]))
    return event_stage(net, m, plans, data)


def measure(seed, rows, v, m, net, student, plans, host, ids, events, tokens, reference):
    packed = pack_cases(rows, ids, ids, host)
    for i, (_, a, b) in enumerate(packed):
        a["events"] = events[i : i + 1]
        b["tokens"] = tokens[i : i + 1]
    fn = Replay(lambda b: predict(v, b)[0].argmax(), packed[0][0])
    teacher = graphs(net, m, plans, packed[0][1], False, stage_fn=event_stage)
    native = graphs(
        net,
        m,
        plans,
        packed[0][2],
        False,
        stage_fn=lambda n, m, p, b: native_stage(n, m, p, b, student),
    )
    encoder = Replay(lambda b: student(b["tokens"]), {"tokens": packed[0][2]["tokens"]})
    times = [[] for _ in range(4)]
    expected = torch.stack(reference).cpu()
    terminal_ties = []
    for i in range(-32, len(rows)):
        for off in range(4):
            j = (i + off) % 4
            b, a, c = packed[i]
            start = perf_counter()
            if j == 0:
                out = fn(b).item()
            elif j == 1:
                out = teacher(a, False)
            elif j == 2:
                out = native(c, False)
            else:
                encoder(c)
            elapsed = 1000 * (perf_counter() - start)
            if i >= 0:
                if j < 3 and out != expected[j, i].item():
                    # Different batch sizes can flip a tie after a terminal first action.
                    other = expected[j, i].item()
                    assert j > 0 and out // 4 == other // 4 and out // 4 in (2, 3), (
                        i,
                        j,
                        out,
                        other,
                    )
                    st = (
                        event_stage(net, m, plans, a)
                        if j == 1
                        else native_stage(net, m, plans, c, student)
                    )
                    eager = dispatch(net, st[:, :10], st[:, 10:26], st[:, -3].long(), plans)
                    assert out == int(eager.item()), (i, j, out, eager)
                    terminal_ties.append([i, j, out, other])
                times[j].append(elapsed)
    print(
        json.dumps(
            dict(
                seed=seed,
                terminal_ties=terminal_ties,
                timing=np.percentile(times, [50, 95], axis=1).T.tolist(),
            )
        ),
        flush=True,
    )


@torch.no_grad()
def evaluate(seed, split, group, v, m, net, student, table):
    length, rows, naive, host, y, valid, times = group
    plans = torch.tensor(PLANS, device="cuda")
    value = returns(y)
    best = value.amax(1)
    result = {}
    bs = batches(rows)
    ctx = cache(m, bs)[2]
    ids = encode(rows)
    tokens = keys(rows)
    events = pack(rows, table)
    direct = torch.cat([predict(v, b)[::5] for b in bs]).argmax(1)
    first = value.reshape(-1, 4, 4).amax(2)
    scores = {}
    for arm in ARMS:
        if arm == "naive":
            h, gap, known, s = net.remember(
                encode(naive), pack(naive, table), cache(m, batches(naive))[2]
            )
        else:
            h, gap, known, s = net.remember(
                ids, events if arm == "teacher" else native_events(student, tokens), ctx
            )
        rank, k, raw = net.select(h, host, plans, gap, known)
        action = dispatch(net, h, rank, k, plans)
        scores[arm] = action
        wrong = value.gather(1, action[:, None]).flatten() < best
        assert not y[torch.arange(len(y), device="cuda"), action, 1, 4].any()
        x = net.diagnostic(raw, s)
        result[arm] = (x, wrong, valid)
    if split == "test":

        def count(a):
            return int(((first.gather(1, a[:, None]).flatten() == best) & valid).sum())

        print(
            json.dumps(
                dict(
                    seed=seed,
                    length=length,
                    n=len(rows),
                    valid=int(valid.sum()),
                    resolve_p95=float(np.percentile(times, 95)),
                    first=[
                        count(direct),
                        count(scores["teacher"] // 4),
                        count(scores["native"] // 4),
                    ],
                    plans=[int((~result[a][1] & valid).sum()) for a in ARMS],
                )
            ),
            flush=True,
        )
        if length == 32:
            measure(
                seed,
                rows,
                v,
                m,
                net,
                student,
                plans,
                host,
                ids,
                events,
                tokens,
                [direct, scores["teacher"], scores["native"]],
            )
    return result


def pooled(rows, arm):
    return [torch.cat(a) for a in zip(*(row[arm] for row in rows), strict=True)]


def assess(seed, arm, data):
    x, bad, valid = pooled(data["fit"], arm)
    mu, std, w = logistic(x[valid], bad[valid])

    def score(split):
        x, bad, valid = pooled(data[split], arm)
        prob = (((x - mu) / std) @ w[:-1] + w[-1]).sigmoid()
        return (1 - prob).masked_fill(~valid, -1.0), bad | ~valid

    threshold, bounds = certificate(*score("risk"), grid=(0.8, 0.9, 0.95, 0.99))
    prob, bad = score("test")

    def counts(t):
        keep = prob >= t
        return [int(keep.sum()), int((bad & keep).sum())]

    print(
        json.dumps(
            dict(
                seed=seed,
                arm=arm,
                threshold=threshold,
                bounds=bounds,
                accepted=counts(threshold),
                diagnostic=counts(0.95),
            )
        ),
        flush=True,
    )
    torch.save(dict(mu=mu, std=std, weight=w, threshold=threshold), DEST / f"risk-{arm}-{seed}.pt")


def main():
    data = {s: generate(s) for s in ("fit", "risk", "test")}
    table = vectors([rows for groups in data.values() for _, a, b, *_ in groups for rows in (a, b)])
    tr, _, _, _ = datasets()
    vb = chunks(
        [r for group in zip(*(variants(tr, i) for i in range(4)), strict=True) for r in group],
        48,
        1,
    )
    for seed in SEEDS:
        v, m, _, _, tasks = components(seed)
        v.set_temperature(torch.ones(3))
        torch.manual_seed(seed)
        train(v.train(), vb.copy(), seed, 240, Weights(coherence=0))
        net = memory(seed, tasks)
        student = NativeStudent().cuda().eval()
        student.load_state_dict(load(DEST / f"student-{seed}.pt"))
        out = {
            split: [evaluate(seed, split, g, v.eval(), m, net, student, table) for g in groups]
            for split, groups in data.items()
        }
        for arm in ("teacher", "native"):
            assess(seed, arm, out)


if __name__ == "__main__":
    main()
