"""Blind retrieval over eight shuffled workflows and single-model latency."""

import json
from time import perf_counter

import numpy as np
import torch
from episode_audit import restore, support_index, tuple_index
from episode_data import OUT, SEEDS, TRAIN, UNKNOWN, base, load, source_model
from episode_latency import pack
from latent_latency import Replay
from torch.nn import functional as F
from transition_fit import DEST, factor_inputs, restore_step
from transition_risk import apply_calibration, features

from akasha_model.episode import similarities, sparse_terms
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence
from akasha_model.transition import retrieve


def group(meta, states, keys):
    def cat(data, k):
        return torch.cat([data[key][k] for key in keys])

    return cat(meta, "ids"), cat(meta, "labels"), {k: cat(states, k) for k in states[keys[0]]}


def bank(meta, states, head, idf, draw):
    keys = ["train"] + ["support_" + k for k in UNKNOWN]
    ids, y, state = group(meta, states, keys)
    indices = [support_index(meta["train"], i, 551 + draw) for i in range(len(TRAIN))]
    offset = len(meta["train"]["ids"])
    for key in keys[1:]:
        indices.append(offset + 16 * draw + torch.arange(16, device=ids.device))
        offset += len(meta[key]["ids"])
    g = torch.Generator(device=ids.device).manual_seed(draw + 235)
    idx = torch.cat(indices)
    idx = idx[torch.randperm(len(idx), generator=g, device=ids.device)]
    _, _, native, h = factor_inputs(head, {k: v[idx] for k, v in state.items()}, ids[idx])
    options = head[2].options
    labels = F.one_hot(tuple_index(y[idx], options), len(options)).float()
    return (F.normalize(sparse_terms(ids[idx]) * idf), F.normalize(native), h), labels


def score(name, ids, state, head, idf, steps, support, cfg):
    opts = head[2].options
    keys, labels = support
    if name in ("v0", "lexical"):
        p = state["v0"]
        prior = p.clamp_min(1e-12).log()[:, torch.arange(5, device=p.device), opts].sum(-1)
        prob = prior.softmax(1)
        if name == "lexical":
            sim = (F.normalize(sparse_terms(ids) * idf) @ keys[0].T)[..., None]
            w = cfg["baseline"]
            prob = retrieve(prior, sim, labels, torch.stack((w[0], w[-1])))
        return prob, 1 - prob.amax(1)
    x, prior, native, h = factor_inputs(head, state, ids)
    if name == "factor":
        prob = prior.softmax(1)
        return prob, 1 - prob.amax(1)
    scores, _, risk = steps[name != "plain"](x, prior, opts)
    if name == "calibrated":
        terms = F.normalize(sparse_terms(ids) * idf)
        f = features(scores, risk, prior, terms, cfg["ref"])
        return scores.softmax(1), apply_calibration(f, cfg["params"])
    if name in ("auto", "permuted"):
        rep = (F.normalize(sparse_terms(ids) * idf), F.normalize(native), h)
        sim = similarities(rep, keys)
        prob = retrieve(
            scores, sim, labels if name == "auto" else labels.roll(1, 0), cfg["weights"]
        )
        # The learned risk is for the prior. Report vote confidence after retrieval.
        return prob, 1 - prob.amax(1)
    return scores.softmax(1), risk.sigmoid()


def forward(name, v, m, args):
    def call(b):
        if name in ("v0", "lexical"):
            state = {"v0": predict(v, b).softmax(-1)[None]}
        else:
            state = dict(zip(("p", "z", "c"), evidence(m, b), strict=True))
        prob, risk = score(name, b["ids"], state, *args)
        return torch.cat((args[0][2].options[prob.argmax(1)].float().flatten(), risk))

    return call


def benchmark(seed, queries, expected, args):
    m = source_model(seed)
    v = base().cuda().eval()
    v.load_state_dict(load(OUT / f"v0-{seed}.pt"))
    names = ["v0", "lexical", "factor", "step", "calibrated", "auto"]
    calls = {}
    for name in names:
        fn = forward(name, v, m, args)
        graph = Replay(fn, queries[0])
        for b in queries[::15]:
            torch.testing.assert_close(graph(b), fn(b).cpu(), atol=1e-5, rtol=1e-5)
        calls[name] = graph
    times = {k: [] for k in names}
    outs = {k: [] for k in names}
    for i in range(-32, len(queries)):
        b = queries[i]
        j = i % len(names)
        for k in names[j:] + names[:j]:
            t = perf_counter()
            out = calls[k](b)
            ms = (perf_counter() - t) * 1000
            if i >= 0:
                times[k].append(ms)
                outs[k].append(out[:5])
    for k in names:
        torch.testing.assert_close(torch.stack(outs[k]), expected[k].float().cpu())
    print(
        json.dumps(
            dict(seed=seed, ms={k: np.percentile(v, [50, 95]).tolist() for k, v in times.items()})
        ),
        flush=True,
    )


@torch.inference_mode()
def main():
    meta, queries = pack()
    for b in queries:
        del b["bank"]
    terms = sparse_terms(meta["train"]["ids"])
    idf = ((1 + len(terms)) / (1 + terms.sum(0))).log()
    cfg = load(OUT / "memory.pt")
    cfg["ref"] = F.normalize(terms * idf)
    for seed in SEEDS:
        cfg["params"], cut = load(DEST / f"risk-{seed}.pt")
        states = load(OUT / f"states-{seed}.pt")
        head = restore(seed, -1)
        steps = {k: restore_step(DEST / f"step-{seed}-{k}.pt") for k in (False, True)}
        for suite, keys in (("known", ["test"]), ("unknown", UNKNOWN)):
            ids, y, state = group(meta, states, keys)
            expected = {}
            for draw in range(10):
                args = head, idf, steps, bank(meta, states, head, idf, draw), cfg
                results = {}
                names = ["auto", "lexical", "permuted"]
                if draw == 0:
                    names += ["v0", "factor", "plain", "step", "calibrated"]
                for name in names:
                    p, risk = score(name, ids, state, *args)
                    pred = head[2].options[p.argmax(1)]
                    if draw == 0:
                        expected[name] = pred
                    ok = (pred == y).all(1)
                    results[name] = [
                        int(ok.sum()),
                        int((pred == y).sum()),
                        float((risk - (~ok).float()).square().mean()),
                    ]
                    if name == "calibrated":
                        accept = risk <= cut
                        results[name].extend([int(accept.sum()), int((ok & accept).sum())])
                print(
                    json.dumps(dict(seed=seed, suite=suite, draw=draw, results=results)), flush=True
                )
                if suite == "unknown" and draw == 0:
                    benchmark(seed, queries, expected, args)


if __name__ == "__main__":
    main()
