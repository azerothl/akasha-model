"""Blind missing-tuple detection and rollback on held-out workflows."""

import json
from time import perf_counter

import numpy as np
import torch
from episode_audit import logistic, restore, subset, support_index, tuple_index
from episode_data import OUT, SEEDS, TRAIN, UNKNOWN, base, load, source_model
from episode_latency import pack
from horizon_transfer import learn, quick, represent
from latent_latency import Replay
from refine_domains import encode, extra
from torch.nn import functional as F
from transition_transfer import bank, group

from akasha_model.composition import independent
from akasha_model.coverage import combination_features, field_evidence, field_risk
from akasha_model.episode import similarities
from akasha_model.guarded_memory import decide, release_cut, support_features
from akasha_model.hybrid_bench import predict
from akasha_model.iterative_memory import IterativeMemory
from akasha_model.latent_joint import evidence
from akasha_model.risk_bound import certificate
from akasha_model.transition import retrieve


@torch.no_grad()
def examples(groups, meta, st, config, model, seed):
    head, idf, net = config
    options = head[2].options
    train = meta["train"]
    idx = torch.cat([support_index(train, i, seed) for i in range(len(TRAIN))])
    keys = represent(train["ids"][idx], subset(st["train"], idx), head, idf)
    ids, labels, state = encode(model, [r for support, _ in groups for r in support])
    other = represent(ids, state, head, idf)
    keys = tuple(torch.cat((a, b)) for a, b in zip(keys, other, strict=True))
    sy = torch.cat((train["labels"][idx], labels))
    tuples = F.one_hot(tuple_index(sy, options), len(options)).float()
    ids, y, state = encode(model, [r for _, queries in groups for r in queries])
    sim = similarities(represent(ids, state, head, idf), keys)
    # Construct positives only for detector training or stress evaluation.
    # Mask all matching support rows without giving the detector their number.
    removed = (y[:, None] == sy).all(2)
    masked = sim.masked_fill(removed[..., None], -1e4)
    return sim, masked, tuples, y


def detector(config, data):
    head, _, net = config
    options = head[2].options
    sim, masked, tuples, y = data
    with torch.no_grad():
        x = []
        for s in (sim[::2], masked[::2]):
            lex = quick(s[:, :, 0], tuples)
            labels = F.one_hot(options[tuples.argmax(1)], 4).float()
            initial = net.fields(s, labels)[0]
            x.append(support_features(s, lex, initial, options))
    return logistic(torch.cat(x), torch.arange(len(y), device=y.device) >= len(y) // 2)


def memory_signals(sim, labels, proposal, a, p, gap, params, rich=False):
    x = field_evidence(sim, labels, proposal, a)
    signals = [gap, field_risk(x, params["fields"]).amax(1)]
    if "combo" in params:
        mu, std, w = params["combo"]
        features = combination_features(sim, labels, a, proposal)
        signals.append((((features - mu) / std) @ w[:-1] + w[-1]).sigmoid())
    if rich or "adaptive" in params:
        top = p.topk(2).values
        signals.extend(
            (1 - top[:, 0], top[:, 0] - top[:, 1], (a.argmax(2) != proposal).float().mean(1))
        )
    return torch.stack(signals, 1)


def assess(config, sim, tuples, params):
    head, _, net = config
    lex = quick(sim[:, :, 0], tuples)
    if not isinstance(params, dict):
        return decide(net, sim, tuples, head[2].options, lex, params)
    options = head[2].options
    a, b, c, p, gap, tried, changed = decide(net, sim, tuples, options, lex, params["base"])
    signals = memory_signals(
        sim, options[tuples.argmax(1)], options[p.argmax(1)], a, p, gap, params
    )
    if "adaptive" in params:
        mu, std, w = params["adaptive"]
        gap = (((signals - mu) / std) @ w[:-1] + w[-1]).sigmoid()
    else:
        gap = signals.amax(1)
    return a, b, c, p, gap, tried, changed


@torch.no_grad()
def tune(config, data, params):
    sim, masked, tuples, y = data
    options = config[0][2].options
    use = (
        slice(3, None, 4)
        if isinstance(params, dict) and "adaptive" in params
        else slice(1, None, 2)
    )
    _, _, _, p, risk, _, _ = assess(config, sim[use], tuples, params)
    _, _, _, blind, gap, _, _ = assess(config, masked[use], tuples, params)
    ok = (options[p.argmax(1)] == y[use]).all(1)
    choices = []
    for threshold in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
        for conf in (0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 0.995):
            keep = (risk < threshold) & (p.amax(1) >= conf)
            false = (gap < threshold) & (blind.amax(1) >= conf)
            if not false.any() and int((keep & ~ok).sum()) * 20 <= int(keep.sum()):
                choices.append((int(keep.sum()), -threshold, conf))
    n, negative, conf = max(choices, default=(0, 0.0, 2.0))
    return -negative, conf


@torch.no_grad()
def calibrate(config, data, params, limit, conf):
    sim, masked, tuples, y = data
    opts = config[0][2].options
    results = []
    for s in (sim, masked):
        _, _, _, p, gap, _, _ = assess(config, s, tuples, params)
        ok = (opts[p.argmax(1)] == y).all(1)
        mass = p.amax(1).masked_fill(gap >= limit, -1.0)
        cut, stats = certificate(mass, ~ok, (conf,))
        results.append((stats, int((gap >= 0.5).sum())))
        if s is sim:
            full = cut
        else:
            stress_errors = int(((mass >= conf) & ~ok).sum())
    return release_cut(full, stress_errors), results


@torch.inference_mode()
def time_graph(seed, queries, config, support, params, limit, conf, expected):
    head, idf, _ = config
    keys, tuples = support
    m = source_model(seed)
    v = base().cuda().eval()
    v.load_state_dict(load(OUT / f"v0-{seed}.pt"))

    def baseline(b):
        p = independent(predict(v, b).softmax(-1)[None], head[2].options)
        return torch.stack((p.argmax(1).float(), p.amax(1)), 1)

    def full(b):
        state = dict(zip(("p", "z", "c"), evidence(m, b), strict=True))
        sim = similarities(represent(b["ids"], state, head, idf), keys)
        _, _, _, p, gap, _, _ = assess(config, sim, tuples, params)
        keep = (gap < limit) & (p.amax(1) >= conf)
        return torch.stack((p.argmax(1), keep.long()), 1)

    graphs = []
    for fn in (baseline, full):
        g = Replay(fn, queries[0])
        for b in queries[::15]:
            torch.testing.assert_close(fn(b).cpu(), g(b), atol=1e-5, rtol=1e-5)
        graphs.append(g)
    times = [[], []]
    outs = []
    for i in range(-32, len(queries)):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter()
            out = graphs[j](queries[i])
            elapsed = (perf_counter() - start) * 1000
            if i >= 0:
                times[j].append(elapsed)
                if j:
                    outs.append(out)
    torch.testing.assert_close(torch.cat(outs), expected.cpu())
    print(
        json.dumps(dict(seed=seed, ms=np.percentile(times, [50, 95], axis=1).T.tolist())),
        flush=True,
    )


@torch.no_grad()
def audit(seed, meta, st, config, params, limit, conf, cut, queries):
    head, idf, _ = config
    opts = head[2].options
    w = load(OUT / "memory.pt")["baseline"][[0, -1]]
    seen = meta["train"]["labels"].unique(dim=0)
    for suite, groups in (("known", ["test"]), ("unknown", UNKNOWN)):
        ids, y, state = group(meta, st, groups)
        q = represent(ids, state, head, idf)
        v = independent(state["v0"], opts)
        novel = ~(y[:, None] == seen).all(-1).any(1)
        for draw in range(10):
            keys, tuples = bank(meta, st, head, idf, draw)
            for restricted in (False, True):
                if restricted and suite == "known":
                    continue
                keep = (
                    (opts[tuples.argmax(1)][:, None] == seen).all(2).any(1)
                    if restricted
                    else torch.ones(len(tuples), device="cuda", dtype=torch.bool)
                )
                sim = similarities(q, tuple(k[keep] for k in keys))
                a, b, c, p, gap, tried, changed = assess(config, sim, tuples[keep], params)
                control = retrieve(v.clamp_min(1e-12).log(), sim[:, :, :1], tuples[keep], w)
                pred = torch.stack(
                    [
                        opts[v.argmax(1)],
                        opts[control.argmax(1)],
                        a.argmax(2),
                        b.argmax(2),
                        c.argmax(2),
                        opts[p.argmax(1)],
                    ],
                    1,
                )
                ok = (pred == y[:, None]).all(2)
                mask = novel if restricted else torch.ones_like(novel)
                partial = (y[:, None] == opts[tuples[keep].argmax(1)]).any(1).all(1) & mask
                accept = (gap < limit) & (p.amax(1) >= conf) & mask
                certified = accept & (p.amax(1) >= cut)
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            suite="missing" if restricted else suite,
                            draw=draw,
                            exact=ok[mask].sum(0).tolist(),
                            partial=[
                                int(partial.sum()),
                                int((partial & (gap >= 0.5)).sum()),
                                int((partial & certified).sum()),
                            ],
                            flag=int((gap[mask] >= 0.5).sum()),
                            attempts=int(tried[mask].sum()),
                            changes=int(changed[mask].sum()),
                            accepted=int(accept.sum()),
                            errors=int((accept & ~ok[:, -1]).sum()),
                            certified=int(certified.sum()),
                            bad=int((certified & ~ok[:, -1]).sum()),
                        )
                    ),
                    flush=True,
                )
                if suite == "unknown" and not restricted and draw == 0:
                    time_graph(
                        seed,
                        queries,
                        config,
                        (keys, tuples),
                        params,
                        limit,
                        cut,
                        torch.stack((p.argmax(1), certified.long()), 1),
                    )


def main():
    meta, queries = pack()
    for b in queries:
        del b["bank"]
    groups = extra()
    for seed in SEEDS:
        st = load(OUT / f"states-{seed}.pt")
        config = learn(seed, meta, st, restore(seed, -1), True, IterativeMemory)
        m = source_model(seed)
        data = examples(groups[:4], meta, st, config, m, seed)
        params = detector(config, data)
        limit, conf = tune(config, data, params)
        cut, stats = calibrate(
            config, examples(groups[4:], meta, st, config, m, seed), params, limit, conf
        )
        print(json.dumps(dict(seed=seed, limit=limit, conf=conf, cut=cut, stats=stats)), flush=True)
        audit(seed, meta, st, config, params, limit, conf, cut, queries)


if __name__ == "__main__":
    main()
