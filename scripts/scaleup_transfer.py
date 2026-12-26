"""Fit frozen transfer heads and calibrate across disjoint chronological cohorts."""

import json

import numpy as np
import torch
from adaptive_official import SEEDS, components
from cascade_bpi import baseline, encode_rows, fit
from cascade_data import CUTS, END, example
from delta_fit import student
from event_data import probes
from history_fit import memory
from history_latency import transfer
from latent_fit import load
from regret_bench import views
from scaleup_fit import KINDS, ROOT, trained
from semantic_data import embed
from stream_data import ROOT as PREVIOUS
from stream_data import archive, traces
from stream_fit import restore_net
from stream_transfer import travel_cuts

from akasha_model.history_fusion import trigrams
from akasha_model.process_risk import predict_process, qualify
from akasha_model.risk_bound import upper
from akasha_model.stream_forecast import NextContext

DIGEST = "0bc3312acf0b9ee5ae6f4ebe9df204005ef11665d62f2d21dd04995161d7532b"


def datasets(extra=()):
    domestic = archive(ROOT / "domestic.xes.gz", DIGEST)
    for name, events, cuts, observation in (
        ("loans", traces("loans"), CUTS, 6),
        ("travel", traces("travel"), travel_cuts(), 6),
        ("domestic", domestic, travel_cuts(), 3),
        *extra,
    ):
        rows = [
            r for seq in events if (r := example(seq, cuts, observation=observation)) is not None
        ]
        print(name, flush=True)
        data, phrases, _, pairs = encode_rows(rows)
        ids = torch.tensor([trigrams(t, 64) for t in phrases], device="cuda")
        known = data[0][0].unique()
        codes = torch.zeros(len(phrases), 384, device="cuda")
        codes[known, torch.arange(len(known), device="cuda")] = 1
        e5 = embed(phrases)
        yield name, (data, phrases, pairs, ids, codes, torch.stack([e5[t] for t in phrases]))


def features(p, batch, pairs):
    _, gaps, y = batch
    prob, idx = p.topk(2)
    a = prob[:, 0]
    empty = idx[:, 0] == pairs.index((END, END))
    x = torch.stack(
        (
            torch.logit(a, eps=1e-5),
            a - prob[:, 1],
            -(p * p.clamp_min(1e-8).log()).sum(1),
            gaps[:, 0],
            gaps[:, -1],
            empty.float(),
        ),
        1,
    )
    return x.cpu().numpy(), (idx[:, 0] == y).cpu().numpy()


def evaluate(seed, arm, domains, directory=ROOT):
    weights, cuts = qualify({name: rows[:2] for name, rows in domains.items()})
    for i, (name, rows) in enumerate(domains.items()):
        x, y = rows[2]
        p = predict_process(x, weights, i, len(domains))
        cutoff, bounds = cuts[name]
        keep = p >= cutoff
        n = int(keep.sum())
        errors = int((keep & ~y).sum())
        print(
            json.dumps(
                dict(
                    process=name,
                    seed=seed,
                    variant=arm,
                    total=len(y),
                    hits=int(y.sum()),
                    brier=float(np.mean((p - y) ** 2)),
                    threshold=cutoff,
                    bounds=bounds,
                    accepted=n,
                    errors=errors,
                    empty=int((keep & (x[:, -1] > 0)).sum()),
                    upper=upper(errors, n, 0.05),
                )
            ),
            flush=True,
        )
    torch.save(
        dict(
            names=list(domains),
            weights=torch.tensor(weights),
            cuts={k: v[0] for k, v in cuts.items()},
        ),
        directory / f"risk-{arm}-{seed}.pt",
    )


def main():
    sources = dict(datasets())
    groups = [*views(), *probes()]
    for seed in SEEDS:
        _, m, _, _, ds = components(seed)
        mem = memory(seed, ds)
        nets = {
            "decision": student(seed, "decision"),
            "joint": restore_net(seed, "joint"),
            **{k: trained(seed, k) for k in KINDS},
        }
        results = {}
        for name, (data, phrases, pairs, ids, codes, e5) in sources.items():
            dest = ROOT / name
            dest.mkdir(exist_ok=True)
            tables = {"v0": baseline(phrases, seed), "e5": e5, "onehot": codes}
            with torch.no_grad():
                tables.update({k: v(ids) for k, v in nets.items()})
            print("domain", name, seed, flush=True)
            for k, table in tables.items():
                for project in [False, True] if k in ("joint", *KINDS) else [False]:
                    predictor = None
                    if project:
                        predictor = NextContext().cuda().eval()
                        path = (PREVIOUS if k == "joint" else ROOT) / f"{k}-{seed}.pt"
                        predictor.load_state_dict(load(path)["forecast"])
                    arm = k + "_future" if project else k
                    prob = fit(seed, arm, table, data, pairs, directory=dest, forecast=predictor)
                    results.setdefault(arm, {})[name] = [
                        features(prob[i], data[i], pairs) for i in (1, 2, 3)
                    ]
        for arm, domains in results.items():
            evaluate(seed, arm, domains)
        with torch.no_grad():
            transfer(groups, m, mem, {f"{k}-{seed}": v for k, v in nets.items()}, None)


if __name__ == "__main__":
    main()
