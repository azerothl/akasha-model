"""Field memory and selective routing without target workflow IDs."""

import json
from time import perf_counter

import numpy as np
import torch
from episode_audit import restore, subset, support_index, tuple_index
from episode_data import OUT, SEEDS, TRAIN, UNKNOWN, base, load, source_model
from episode_latency import pack
from latent_latency import Replay
from torch.nn import functional as F
from transition_fit import DEST, factor_inputs, fit, restore_step
from transition_transfer import bank, group

from akasha_model.composition import cutoff, field_votes, fit_router, independent, route
from akasha_model.episode import similarities, sparse_terms
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence
from akasha_model.transition import retrieve

NAMES = ["v0", "joint_factor", "transition", "independent", "lexical", "memory", "route"]


def separate(x, options):
    # Marginalize constraint and effect codes before combining individual fields.
    op, eff, lim = x[:, :3, -4:].unbind(1)

    def bits(p):
        a = p.reshape(-1, 2, 2)
        return F.pad(a.sum(2), (0, 2)), F.pad(a.sum(1), (0, 2))

    write, money = bits(eff)
    time, account = bits(lim)
    return independent(torch.stack((op, write, time, money, account), 1), options)


def query(state, ids, head, net, idf):
    opt = head[2].options
    x, prior, native, h = factor_inputs(head, state, ids)
    scores = net(x, prior, opt)[0]
    v = independent(state["v0"], opt)
    ps = torch.stack((v, prior.softmax(1), scores.softmax(1), separate(x, opt)), 1)
    return ps, (F.normalize(sparse_terms(ids) * idf), F.normalize(native), h)


def extend(q, support, opt, w, lex):
    ps, rep = q
    keys, labels = support
    sim = similarities(rep, keys)
    votes = field_votes(sim, labels, w)
    memory = independent(votes, opt)
    lexical = retrieve(
        ps[:, 0].clamp_min(1e-12).log(), sim[:, :, :1], support_tuple(labels, opt), lex
    )
    return torch.cat((ps, lexical[:, None], memory[:, None]), 1)


def support_tuple(labels, opt):
    return (labels.argmax(-1)[:, None] == opt).all(-1).float()


def source(seed, head, meta, st, fold):
    tr = meta["train"]
    val = meta["validation"]
    keep = tr["domains"] != fold
    terms = sparse_terms(tr["ids"][keep])
    idf = ((1 + len(terms)) / (1 + terms.sum(0))).log()
    if fold < 0:
        net = restore_step(DEST / f"step-{seed}-True.pt")
    else:
        with torch.no_grad():
            x, p, _, _ = factor_inputs(head, subset(st["train"], keep), tr["ids"][keep])
        net = fit(seed, x, p, tr["labels"][keep], head[2].options, True)
    with torch.no_grad():
        idx = val["domains"] == fold if fold >= 0 else val["domains"] >= 0
        q = query(subset(st["validation"], idx), val["ids"][idx], head, net, idf)
        si = torch.cat([support_index(tr, i, seed) for i in range(len(TRAIN))])
        support = query(subset(st["train"], si), tr["ids"][si], head, net, idf)[1]
        labels = F.one_hot(tr["labels"][si], 4).float()
        return q, (support, labels), val["labels"][idx], net, idf


def learn(seed, meta, st, head, lex):
    full = source(seed, head, meta, st, -1)
    rows = [source(seed, restore(seed, i), meta, st, i) for i in range(len(TRAIN))]
    w = torch.tensor([[10.0, 1.0, 0.0, 0.0, 0.0]] * 5, device="cuda", requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.15)
    train = [(similarities(q[1], s[0])[::3], s[1], y[::3]) for q, s, y, _, _ in rows]
    for _ in range(100):
        loss = 0.0
        for sim, labels, y in train:
            p = field_votes(sim, labels, w)
            loss = loss - p.gather(2, y[:, :, None]).clamp_min(1e-9).log().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    w = w.detach()
    opt = head[2].options
    batches = [(extend(q, s, opt, w, lex), tuple_index(y, opt)) for q, s, y, _, _ in rows + [full]]

    def split(i):
        # Assign each validation query the same role in full and masked views.
        assert torch.equal(batches[-1][1], torch.cat([b[1] for b in batches[:-1]]))
        return [
            torch.cat([t[i::3] for a in values for t in a.split(80)])
            for values in zip(*batches, strict=True)
        ]

    params = fit_router(*split(1))
    ps, y = split(2)
    chosen, risk, _ = route(ps, params)
    cut = cutoff(risk, chosen.argmax(1) != y)
    return (head, full[3], full[4]), (opt, w, lex), params, cut


def decide(ps, params, cut):
    chosen, risk, idx = route(ps, params)
    return torch.cat(
        (ps.argmax(-1), chosen.argmax(1)[:, None], idx[:, None], (risk <= cut)[:, None]), 1
    )


@torch.inference_mode()
def benchmark(seed, queries, config, support, expected):
    m = source_model(seed)
    v = base().cuda().eval()
    v.load_state_dict(load(OUT / f"v0-{seed}.pt"))
    features, weights, params, cut = config

    def forward(b):
        state = dict(zip(("p", "z", "c"), evidence(m, b), strict=True))
        state["v0"] = predict(v, b).softmax(-1)[None]
        ps = extend(query(state, b["ids"], *features), support, *weights)
        return decide(ps, params, cut)

    def baseline(b):
        return independent(predict(v, b).softmax(-1)[None], weights[0]).argmax(1)

    fns = [baseline, forward]
    graphs = [Replay(f, queries[0]) for f in fns]
    for fn, g in zip(fns, graphs, strict=True):
        for b in queries[::15]:
            torch.testing.assert_close(fn(b).cpu(), g(b))
    times = [[], []]
    outs = []
    for i in range(-32, len(queries)):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter()
            out = graphs[j](queries[i])
            elapsed = 1000 * (perf_counter() - start)
            if i >= 0:
                times[j].append(elapsed)
                if j == 1:
                    outs.append(out)
    torch.testing.assert_close(torch.cat(outs), expected.cpu())
    print(
        json.dumps(dict(seed=seed, ms=np.percentile(times, [50, 95], axis=1).T.tolist())),
        flush=True,
    )


@torch.no_grad()
def audit(seed, meta, st, config, queries):
    features, weights, params, cut = config
    opt = weights[0]
    for name, keys in (("known", ["test"]), ("unknown", UNKNOWN)):
        ids, y, state = group(meta, st, keys)
        novel = ~(y[:, None] == meta["train"]["labels"].unique(dim=0)).all(-1).any(1)
        q = query(state, ids, *features)
        for draw in range(10):
            keys, tuples = bank(meta, st, features[0], features[2], draw)
            support = keys, F.one_hot(opt[tuples.argmax(1)], 4).float()
            # Diagnostic with no support tuple outside the source label space.
            allowed = (
                (opt[tuples.argmax(1)][:, None] == meta["train"]["labels"].unique(dim=0))
                .all(-1)
                .any(1)
            )
            restricted = tuple(t[allowed] for t in keys), support[1][allowed]
            blind = decide(extend(q, restricted, *weights), params, cut)
            unseen = (opt[blind[novel, : len(NAMES)]] == y[novel, None]).all(-1)
            ps = extend(q, support, *weights)
            out = decide(ps, params, cut)
            hits = opt[out[:, : len(NAMES)]] == y[:, None]
            exact = hits.all(-1)
            keep = out[:, -1].bool()
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        suite=name,
                        draw=draw,
                        cut=float(cut),
                        hits=exact.sum(0).tolist(),
                        novel=exact[novel].sum(0).tolist(),
                        restricted=unseen.sum(0).tolist(),
                        routes=out[:, -2].bincount(minlength=6).tolist(),
                        accepted=int(keep.sum()),
                        correct=int((keep & exact[:, -1]).sum()),
                    )
                ),
                flush=True,
            )
            if name == "unknown" and draw == 0:
                benchmark(seed, queries, config, support, out)


def main():
    meta, queries = pack()
    for b in queries:
        del b["bank"]
    lex = load(OUT / "memory.pt")["baseline"][[0, -1]]
    for seed in SEEDS:
        st = load(OUT / f"states-{seed}.pt")
        head = restore(seed, -1)
        config = learn(seed, meta, st, head, lex)
        audit(seed, meta, st, config, queries)


if __name__ == "__main__":
    main()
