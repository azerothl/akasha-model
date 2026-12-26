"""Measure decomposition, recomposition and conditional graph execution."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from compose_transfer import source, support_tuple
from episode_audit import restore, tuple_index
from episode_data import OUT, SEEDS, TRAIN, UNKNOWN, base, load, source_model
from episode_latency import pack
from latent_latency import Replay
from torch.nn import functional as F
from transition_fit import factor_inputs
from transition_transfer import bank, group

from akasha_model.composition import independent
from akasha_model.episode import similarities, sparse_terms
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence
from akasha_model.primitive import PrimitiveMemory, retrieval_loss
from akasha_model.risk_bound import certificate
from akasha_model.transition import retrieve


def quick(sim, tuples):
    val, idx = sim.topk(16)
    return (tuples[idx] * (val * 17).softmax(-1)[..., None]).sum(1)


def learn(seed, meta, st, head, balanced, factory=PrimitiveMemory):
    torch.manual_seed(seed)
    net = factory().cuda()
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.003 if factory is not PrimitiveMemory else 0.025 if balanced else 0.07,
    )
    options = head[2].options
    data = []
    for i in range(len(TRAIN)):
        q, (keys, labels), y, _, _ = source(seed, restore(seed, i), meta, st, i)
        sim = similarities(q[1], keys)[::2]
        lex = quick(sim[:, :, 0], support_tuple(labels, options))
        target = tuple_index(y[::2], options)
        data.append((sim, labels, lex, y[::2], target, None))
        if balanced:
            # Remove exact matches using training labels only.
            excluded = (labels.argmax(-1)[None] == y[::2, None]).all(-1)
            assert ((~excluded).sum(1) >= 16).all()
            missing = quick(
                sim[:, :, 0].masked_fill(excluded, -1e4), support_tuple(labels, options)
            )
            data.append((sim, labels, missing, y[::2], target, excluded))
    for _ in range(120):
        loss = sum(
            (0.10 if mask is not None and factory is not PrimitiveMemory else 1.0)
            * retrieval_loss(net(s, support, options, p, mask), y, t)
            for s, support, p, y, t, mask in data
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    q, (keys, labels), y, _, idf = source(seed, head, meta, st, -1)
    net.eval()
    if factory is not PrimitiveMemory:
        return head, idf, net
    with torch.no_grad():
        sim = similarities(q[1], keys)
        lex = quick(sim[:, :, 0], support_tuple(labels, options))
        mix = net(sim, labels, options, lex)[0]
        target = tuple_index(y, options)

        def select(t):
            return torch.where(lex.amax(1, keepdim=True) >= t, lex, mix)

        # Optimize validation exact, breaking ties in favour of fewer calls.
        threshold = max(
            [0.3, 0.5, 0.7, 0.9, 1.1],
            key=lambda t: int((select(t)[::2].argmax(1) == target[::2]).sum()),
        )
        p = select(threshold)[1::2]
        cut, bounds = certificate(p.amax(1), p.argmax(1) != target[1::2], (0.5, 0.75, 0.9, 0.98))
    print(json.dumps(dict(seed=seed, threshold=threshold, cut=cut, bounds=bounds)), flush=True)
    return head, idf, net, threshold, cut


def represent(ids, state, head, idf):
    _, _, native, h = factor_inputs(head, state, ids)
    return F.normalize(sparse_terms(ids) * idf), F.normalize(native), h


def benchmark(seed, queries, config, support, expected):
    head, idf, net, threshold, cut = config
    keys, tuples = support
    options = head[2].options
    labels = F.one_hot(options[tuples.argmax(1)], 4).float()
    v = base().cuda().eval()
    v.load_state_dict(load(OUT / f"v0-{seed}.pt"))
    m = source_model(seed)

    def output(p):
        mass, idx = p.max(1)
        return torch.stack((idx.float(), mass), 1)

    def baseline(b):
        return output(independent(predict(v, b).softmax(-1)[None], options))

    def fast(b):
        sim = F.normalize(sparse_terms(b["ids"]) * idf) @ keys[0].T
        return output(quick(sim, tuples))

    def slow(b):
        state = dict(zip(("p", "z", "c"), evidence(m, b), strict=True))
        sim = similarities(represent(b["ids"], state, head, idf), keys)
        return output(net(sim, labels, options, quick(sim[:, :, 0], tuples))[0])

    calls = []
    for fn in (baseline, fast, slow):
        g = Replay(fn, queries[0])
        for b in queries[::15]:
            torch.testing.assert_close(fn(b).cpu(), g(b), atol=1e-5, rtol=1e-5)
        calls.append(g)
    times = [[], []] if not hasattr(net, "rounds") else [[], [], []]
    recorded = []
    for i in range(-32, len(queries)):
        b = queries[i]
        for j in ((i + k) % len(times) for k in range(len(times))):
            t = perf_counter()
            out = calls[j](b)
            if j == 1 and out[0, 1].item() < threshold:
                out = calls[2](b)
            if j:
                accepted = out[0, 1].item() >= cut
            ms = (perf_counter() - t) * 1000
            if i >= 0:
                times[j].append(ms)
                if j == 1:
                    recorded.append((int(out[0, 0]), accepted))
    assert recorded == expected
    print(
        json.dumps(dict(seed=seed, ms=np.percentile(times, [50, 95], axis=1).T.tolist())),
        flush=True,
    )


@torch.inference_mode()
def audit(seed, meta, st, config, queries, diagnostic=None):
    head, idf, net, threshold, cut = config
    options = head[2].options
    w = load(OUT / "memory.pt")["baseline"][[0, -1]]
    seen = meta["train"]["labels"].unique(dim=0)
    for suite, groups in (("known", ["test"]), ("unknown", UNKNOWN)):
        ids, y, state = group(meta, st, groups)
        rep = represent(ids, state, head, idf)
        v = independent(state["v0"], options)
        novel = ~(y[:, None] == seen).all(-1).any(1)
        for draw in range(10):
            support = bank(meta, st, head, idf, draw)
            keys, tuples = support
            sy = options[tuples.argmax(1)]
            for restricted in (False, True):
                if restricted and suite == "known":
                    continue
                keep = (
                    (sy[:, None] == seen).all(-1).any(1)
                    if restricted
                    else torch.ones_like(sy[:, 0], dtype=torch.bool)
                )
                sim = similarities(rep, tuple(k[keep] for k in keys))
                lex = quick(sim[:, :, 0], tuples[keep])
                control = retrieve(v.clamp_min(1e-12).log(), sim[:, :, :1], tuples[keep], w)
                mix, margins, votes = net(sim, F.one_hot(sy[keep], 4).float(), options, lex)
                details = {}
                if diagnostic is not None:
                    with_mask = novel if restricted else torch.ones_like(novel)
                    for rounds in (0, 1):
                        net.rounds = rounds
                        _, marg, _ = net(sim, F.one_hot(sy[keep], 4).float(), options, lex)
                        details[f"round{rounds}"] = int(
                            ((marg.argmax(2) == y).all(1) & with_mask).sum()
                        )
                    net.rounds = 3
                fast = lex.amax(1) >= threshold
                chosen = torch.where(fast[:, None], lex, mix)
                accept = chosen.amax(1) >= cut
                predictions = torch.stack(
                    [
                        p.argmax(1)
                        for p in (v, control, lex, independent(margins, options), mix, chosen)
                    ],
                    1,
                )
                ok = (options[predictions] == y[:, None]).all(-1)
                found = votes.argmax(-1) == y[:, :, None]
                mask = novel if restricted else torch.ones_like(novel)
                if diagnostic is not None:
                    tentative = (chosen.amax(1) >= diagnostic) & mask
                    details.update(
                        tentative=int(tentative.sum()), errors=int((tentative & ~ok[:, -1]).sum())
                    )
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            suite=suite,
                            **details,
                            draw=draw,
                            restricted=restricted,
                            n=int(mask.sum()),
                            exact=ok[mask].sum(0).tolist(),
                            top1=int(found[mask, :, 0].sum()),
                            top16=int(found[mask].any(2).sum()),
                            available=int(found[mask].any(2).all(1).sum()),
                            fast=int(fast[mask].sum()),
                            accepted=int(accept[mask].sum()),
                            correct=int((accept & ok[:, -1] & mask).sum()),
                        )
                    ),
                    flush=True,
                )
                if suite == "unknown" and not restricted and draw == 0:
                    expected = list(zip(predictions[:, -1].tolist(), accept.tolist(), strict=True))
                    benchmark(seed, queries, config, support, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    meta, queries = pack()
    for b in queries:
        del b["bank"]
    for seed in SEEDS:
        st = load(OUT / f"states-{seed}.pt")
        config = learn(seed, meta, st, restore(seed, -1), args.balanced)
        audit(seed, meta, st, config, queries)
