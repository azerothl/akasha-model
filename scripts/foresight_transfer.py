"""Frozen transfer, temporal probes and separate risk thresholds for four processes."""

import numpy as np
import torch
from adaptive_official import SEEDS, components
from cascade_bpi import baseline, fit
from event_data import probes
from foresight_data import PAYMENTS, ROOT
from foresight_fit import CONFIG, Candidate
from foresight_roll import ORIGINS, frozen
from history_fit import memory
from history_latency import transfer
from regret_bench import views
from scaleup_fit import trained
from scaleup_transfer import datasets, evaluate, features
from stream_data import archive
from stream_transfer import travel_cuts


def variants(seed, phrases, ids, onehot, e5, nets, rolls):
    yield "v0", baseline(phrases, seed), None, False
    yield "onehot", onehot, None, False
    yield "e5", e5, None, False
    for name in ORIGINS:
        table = nets[name](ids)
        yield name, table, None, False
        yield name + "_future", table, rolls[name].first, False
        yield name + "_roll", table, rolls[name].pooled, False
        yield name + "_cost", table, rolls[name].pooled, True


def plans(seed, groups, nets, rolls):
    _, m, _, _, tasks = components(seed)
    mem = memory(seed, tasks)
    encoders = {f"{k}-{seed}": v for k, v in nets.items()}
    resolvers = {}
    for k in ("state", "retain", "safe", "slim"):
        origin = CONFIG[k][0]
        tag = f"{k}-{seed}"
        encoders[tag] = nets[origin]
        resolvers[tag] = Candidate(seed, k, sorted(tasks), nets[origin], rolls[origin]).head.resolve
    with torch.no_grad():
        transfer(groups, m, mem, encoders, None, resolvers=resolvers)


def main():
    payments = archive(ROOT / "payments.xes.gz", PAYMENTS)
    sources = dict(datasets((("payments", payments, travel_cuts(), 3),)))
    groups = [*views(), *probes()]
    for seed in SEEDS:
        nets = {k: trained(seed, k).requires_grad_(False) for k in ORIGINS}
        rolls = {k: frozen(seed, k) for k in ORIGINS}
        results = {}
        for name, (data, phrases, pairs, ids, onehot, e5) in sources.items():
            dest = ROOT / name
            dest.mkdir(exist_ok=True)
            print("domain", name, seed, flush=True)
            for arm, table, predictor, selective in variants(
                seed, phrases, ids, onehot, e5, nets, rolls
            ):
                result = fit(
                    seed,
                    arm,
                    table,
                    data,
                    pairs,
                    directory=dest,
                    forecast=predictor,
                    selective=selective,
                )
                prob, logits = result if selective else (result, None)
                rows = []
                for i in (1, 2, 3):
                    x, y = features(prob[i], data[i], pairs)
                    if selective:
                        # Keep the empty-pair indicator in the last column.
                        x = np.column_stack((logits[i].cpu().numpy(), x))
                    rows.append((x, y))
                results.setdefault(arm, {})[name] = rows
        for arm, domains in results.items():
            evaluate(seed, arm, domains, directory=ROOT)
        plans(seed, groups, nets, rolls)


if __name__ == "__main__":
    main()
