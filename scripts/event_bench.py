"""Paired graph replay for associative recall, event updates and selective risk."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from adaptive_official import components
from compact_bench import dispatch, pack_cases
from compact_fit import encode
from episode_data import SEEDS, Weights, chunks, load, train
from event_data import clauses, pack, probes, vectors
from event_fit import OUT, model
from latent_latency import Replay
from plan_cases import simulate
from regret_bench import LIMIT, graphs, views
from semantic_data import datasets, variants
from semantic_fit import batches, cache
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from akasha_model.case_world import PLANS, returns
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import filtered_evidence
from akasha_model.regret import RegretWorld


def event_stage(net, m, plans, b):
    h, conflict, known, s = net.remember(b["x"], b["events"], filtered_evidence(m, b))
    rank, k, r = net.select(h, b["flags"], plans, conflict, known)
    risk = net.guarded(net.calibrate(r, s, b["flags"]), b["events"])
    return torch.cat((h, rank, k[:, None], rank.argmax(1, keepdim=True), risk[:, None]), 1)


def timing(seed, name, v, m, old, net, plans, rows, ids, events, host, reference):
    packed = pack_cases(rows, ids, ids, host)
    for i, (_, item, _) in enumerate(packed):
        item["events"] = events[i : i + 1]
    baseline = Replay(lambda b: predict(v, b)[0].argmax(), packed[0][0])
    before = graphs(old, m, plans, packed[0][2], False)
    after = graphs(net, m, plans, packed[0][1], False, stage_fn=event_stage)
    times = [[] for _ in range(4)]
    expected = torch.stack(reference).cpu()
    for i in range(-32, len(rows)):
        b, item, prev = packed[i]
        for offset in range(4):
            j = (offset + i) % 4
            start = perf_counter()
            if j == 0:
                result = baseline(b).item()
            elif j == 1:
                result = before(prev, False)
            else:
                result = after(item, j == 3)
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
def embedding_cost(rows):
    directory = "runs/latent/e5"
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    e5 = AutoModel.from_pretrained(directory, local_files_only=True).cuda().eval()
    times = []
    for i in range(-16, 96):
        start = perf_counter()
        phrases = list(dict.fromkeys(w for e in clauses([rows[i]])[0] for w in e if w))
        x = tok(["query: " + s for s in phrases], padding=True, return_tensors="pt").to("cuda")
        mask = x.attention_mask[..., None]
        h = e5(**x).last_hidden_state
        F.normalize((h * mask).sum(1) / mask.sum(1), dim=1)
        torch.cuda.synchronize()
        if i >= 0:
            times.append(1000 * (perf_counter() - start))
    print(json.dumps(dict(encoder_ms=np.percentile(times, [50, 95]).tolist())), flush=True)


@torch.inference_mode()
def measure(seed, v, m, old, net, groups, table):
    plans = torch.tensor(PLANS, device="cuda")
    for name, rows, host, y in groups:
        ids = encode(rows)
        events = pack(rows, table)
        bs = batches(rows)
        c = cache(m, bs)[2]
        direct = torch.cat([predict(v, b)[::5] for b in bs]).argmax(1)
        metrics = {}
        choices = []
        for arm in ("regret", "associative", "temporal"):
            if arm == "regret":
                h, gap, known = old.read_memory(ids, c)
            else:
                h, gap, known, s = net.remember(ids, events, c, temporal=arm == "temporal")
            rank, k, r = net.select(h, host, plans, gap, known)
            pick = dispatch(net, h, rank, k, plans)
            choices.append(pick)
            result = simulate(y, pick // 4, pick)
            assert result["harm2"] == 0
            reward = returns(y)
            wrong = reward.gather(1, pick[:, None]).flatten() < reward.amax(1)
            if name.startswith("conflict") or name == "simultaneous":
                wrong = torch.ones_like(wrong)
            risk = net.calibrate(r, s, host) if arm == "temporal" else r
            pre_guard = risk <= LIMIT
            if arm == "temporal":
                risk = net.guarded(risk, events)
            keep = risk <= LIMIT
            result.update(
                before_guard=[int(pre_guard.sum()), int((pre_guard & wrong).sum())],
                accepted=int(keep.sum()),
                errors=int((keep & wrong).sum()),
                raw_kept=int((r <= LIMIT).sum()),
                raw_errors=int(((r <= LIMIT) & wrong).sum()),
                conflict=int((gap > 0.5).sum()),
                brier=float((risk - wrong.float()).square().mean()),
            )
            metrics[arm] = result
        print(
            json.dumps(
                dict(
                    seed=seed, view=name, n=len(rows), v0=simulate(y, direct, None), metrics=metrics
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
                rows,
                ids,
                events,
                host,
                [direct, choices[0], pick, pick.masked_fill(~keep, -1)],
            )


def main():
    groups = [*views(), *probes()]
    table = vectors([rows for _, rows, _, _ in groups])
    rows, _, _, _ = datasets()
    training = [variants(rows, i) for i in range(4)]
    vb = chunks([r for group in zip(*training, strict=True) for r in group], 48, 1)
    for seed in SEEDS:
        v, m, _, _, tasks = components(seed)
        v.set_temperature(torch.ones(3))
        torch.manual_seed(seed)
        train(v.train(), vb.copy(), seed, 240, Weights(coherence=0))
        old = RegretWorld(tasks).cuda().eval()
        old.load_state_dict(load(Path("runs/regret") / f"regret-{seed}.pt"))
        net = model(tasks)
        net.load_state_dict(load(OUT / f"events-{seed}.pt"))
        measure(seed, v.eval(), m, old, net, groups, table)
    embedding_cost(next(rows for name, rows, _, _ in groups if name == "update"))


if __name__ == "__main__":
    main()
