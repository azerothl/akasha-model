"""One transfer head per frozen encoder on a process excluded from NCM training."""

import json
from datetime import datetime, timezone

import torch
from adaptive_official import SEEDS, components
from cascade_bpi import baseline, encode_rows, fit, score
from cascade_data import example
from cascade_fit import restore_student
from delta_fit import student
from event_data import probes
from history_fit import memory
from history_latency import transfer
from latent_fit import load
from regret_bench import views
from semantic_data import embed
from stream_data import ROOT
from stream_fit import KINDS, restore_net

from akasha_model.history_fusion import trigrams
from akasha_model.stream_forecast import NextContext


def travel_cuts():
    return [
        datetime(y, m, 1, tzinfo=timezone.utc).timestamp()
        for y, m in ((2017, 1), (2018, 6), (2018, 8), (2018, 10), (2019, 1))
    ]


def main():
    cuts = travel_cuts()
    with (ROOT / "travel.jsonl").open(encoding="utf8") as f:
        rows = [r for line in f if (r := example(json.loads(line), cuts)) is not None]
    data, phrases, markov, pairs = encode_rows(rows)
    score(0, "last", markov, data, pairs)
    teacher = embed(phrases)
    ids = torch.tensor([trigrams(t, 64) for t in phrases], device="cuda")
    groups = [*views(), *probes()]
    for seed in SEEDS:
        _, m, _, _, ds = components(seed)
        mem = memory(seed, ds)
        nets = {
            "decision": student(seed, "decision"),
            "context": restore_student(seed, "context"),
            **{k: restore_net(seed, k) for k in KINDS},
        }
        tables = {"v0": baseline(phrases, seed), "e5": torch.stack([teacher[t] for t in phrases])}
        known = data[0][0].unique()
        codes = torch.zeros(len(phrases), 384, device="cuda")
        codes[known, torch.arange(len(known), device="cuda")] = 1
        tables["onehot"] = codes
        with torch.no_grad():
            tables.update({k: v(ids) for k, v in nets.items()})
        for name, table in tables.items():
            fit(seed, name, table, data, pairs, directory=ROOT)
        for k in ("process", "joint"):
            predictor = NextContext().cuda().eval()
            predictor.load_state_dict(load(ROOT / f"{k}-{seed}.pt")["forecast"])
            fit(seed, k + "_future", tables[k], data, pairs, directory=ROOT, forecast=predictor)
        with torch.no_grad():
            transfer(groups, m, mem, {f"{k}-{seed}": v for k, v in nets.items()}, None)


if __name__ == "__main__":
    main()
