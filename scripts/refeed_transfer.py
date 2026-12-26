"""Frozen transfer with held-out risk features and temporal support checks."""

import json

import numpy as np
import torch
from adaptive_official import SEEDS, components
from cascade_bpi import baseline, fit, process_inputs, train_head
from event_data import BANK, RELATIONS, UNSEEN, check_splits, probes
from foresight_data import PAYMENTS
from foresight_data import ROOT as PREVIOUS
from foresight_fit import Candidate as Previous
from foresight_roll import ORIGINS, frozen
from history_fit import memory
from history_latency import transfer
from refeed_fit import Candidate
from refeed_roll import ROOT, predictors
from regret_bench import views
from scaleup_fit import trained
from scaleup_transfer import datasets, evaluate, features
from stream_data import archive
from stream_transfer import travel_cuts

from akasha_model.history_fusion import trigrams
from akasha_model.refeed import SupportedRelation, split_change
from akasha_model.stream_risk import _fit


def risk_features(x):
    mass, gap, entropy, *_ = x.T
    return np.column_stack((np.ones(len(x)), x, gap * entropy, mass * gap, x[:, -1] * mass))


def cross_fit(seed, table, data, pairs, predictor):
    # One row per training trace. The supervised readout is refitted from
    # scratch in every fold. Test, risk and calibration are never inputs.
    torch.manual_seed(seed)
    h = process_inputs(table, data[:1], predictor)[0]
    split = torch.randperm(len(h), device=h.device) % 5
    oof = h.new_empty((len(h), len(pairs)))
    for k in range(5):
        val = split == k
        net, _ = train_head(h[~val], data[0][2][~val], pairs)
        with torch.no_grad():
            oof[val] = net(h[val]).softmax(1)
    x, y = features(oof, data[0], pairs)
    return _fit(risk_features(x), y)


def variants(seed, phrases, ids, onehot, e5, nets, rolls, feedback):
    yield "v0", baseline(phrases, seed), None
    yield "onehot", onehot, None
    yield "e5", e5, None
    for name in ORIGINS:
        table = nets[name](ids)
        yield name, table, None
        yield name + "_future", table, rolls[name].first
        for kind in ("greedy", "soft", "locked"):
            yield name + "_" + kind, table, feedback[name][kind]


@torch.no_grad()
def plans(seed, groups, nets, rolls, feedback):
    _, m, _, _, tasks = components(seed)
    mem = memory(seed, tasks)
    encoders = {f"{k}-{seed}": v for k, v in nets.items()}
    resolvers = {}
    for origin, old, new in (("scale", "safe", "guard"), ("compact", "slim", "protected")):
        net = nets[origin]
        prior = Previous(seed, old, sorted(tasks), net, rolls[origin])
        current = Candidate(seed, new, sorted(tasks), net, feedback[origin]["soft"])

        def encode(words, net=net):
            return net(torch.tensor([trigrams(t, 64) for t in words], device="cuda"))

        links = [encode(row) for row in RELATIONS]
        support = SupportedRelation(current.head, links)
        for tag, resolver in (
            (old, prior.head.resolve),
            (new + "_open", current.head.resolve),
            (new, support),
        ):
            encoders[f"{tag}-{seed}"] = net
            resolvers[f"{tag}-{seed}"] = resolver
        mixed = [
            a[0] + " " + b[0]
            for i, a in enumerate(RELATIONS)
            for j, b in enumerate(RELATIONS)
            if i != j
        ]
        statuses = {s for group in BANK for s in group}
        # No connector vocabulary in the parser for this additional probe.
        unknown = ("pending a later review of", "sous réserve de", "a falta de")
        spans = [
            split_change(group[i] + " " + op + " " + group[i ^ 1], statuses)
            for group in BANK[:3]
            for i in range(6)
            for op in unknown
        ]
        assert all(middle in unknown for _, middle, _ in spans)
        for kind, link in (
            ("known", torch.cat(links)),
            ("unseen", encode(UNSEEN)),
            ("mixed", encode(mixed)),
            ("free", encode([middle for _, middle, _ in spans])),
        ):
            a = torch.zeros(len(link), 6, device="cuda")
            a[:, 0] = 100
            _, state = support(
                mem, a, a.flip(1), link, torch.ones(len(link), device="cuda", dtype=torch.bool)
            )
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=new,
                        connector=kind,
                        total=len(link),
                        cutoff=float(support.cutoff),
                        rejected=int(state[:, -1].sum()),
                    )
                ),
                flush=True,
            )
    transfer(groups, m, mem, encoders, None, resolvers=resolvers)


def main():
    check_splits()
    payments = archive(PREVIOUS / "payments.xes.gz", PAYMENTS)
    sources = dict(datasets((("payments", payments, travel_cuts(), 3),)))
    groups = [*views(), *probes()]
    for seed in SEEDS:
        nets = {k: trained(seed, k).requires_grad_(False) for k in ORIGINS}
        rolls = {k: frozen(seed, k) for k in ORIGINS}
        feedback = {k: predictors(k, seed, rolls[k]) for k in ORIGINS}
        results = {}
        for name, (data, phrases, pairs, ids, onehot, e5) in sources.items():
            dest = ROOT / name
            dest.mkdir(exist_ok=True)
            print("domain", name, seed, flush=True)
            for arm, table, predictor in variants(
                seed, phrases, ids, onehot, e5, nets, rolls, feedback
            ):
                prob = fit(seed, arm, table, data, pairs, directory=dest, forecast=predictor)
                rows = [features(prob[i], data[i], pairs) for i in (1, 2, 3)]
                results.setdefault(arm, {})[name] = rows
                if arm.endswith("_soft"):
                    w = cross_fit(seed, table, data, pairs, predictor)
                    torch.save(torch.tensor(w), dest / f"oof-{arm}-{seed}.pt")
                    results.setdefault(arm + "_oof", {})[name] = [
                        (np.column_stack((risk_features(x) @ w, x)), y) for x, y in rows
                    ]
        for arm, domains in results.items():
            evaluate(seed, arm, domains, directory=ROOT)
        plans(seed, groups, nets, rolls, feedback)


if __name__ == "__main__":
    main()
