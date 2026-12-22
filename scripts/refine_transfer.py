"""Tune conditional execution on four new workflows and check risk on four others."""

import json

import torch
from episode_audit import restore, subset, support_index, tuple_index
from episode_data import OUT, SEEDS, TRAIN, load, source_model
from episode_latency import pack
from horizon_transfer import audit, learn, quick, represent
from refine_domains import encode, extra
from torch.nn import functional as F

from akasha_model.episode import similarities
from akasha_model.iterative_memory import IterativeMemory
from akasha_model.risk_bound import certificate


@torch.inference_mode()
def evaluate(groups, meta, st, config, model, seed):
    head, idf, net = config
    options = head[2].options
    tr = meta["train"]
    idx = torch.cat([support_index(tr, i, seed) for i in range(len(TRAIN))])
    keys = represent(tr["ids"][idx], subset(st["train"], idx), head, idf)
    ids, labels, state = encode(model, [r for support, _ in groups for r in support])
    other = represent(ids, state, head, idf)
    keys = tuple(torch.cat((a, b)) for a, b in zip(keys, other, strict=True))
    sy = torch.cat((tr["labels"][idx], labels))
    tuples = F.one_hot(tuple_index(sy, options), len(options)).float()
    ids, y, state = encode(model, [r for _, queries in groups for r in queries])
    sim = similarities(represent(ids, state, head, idf), keys)
    lex = quick(sim[:, :, 0], tuples)
    mix = net(sim, F.one_hot(sy, 4).float(), options, lex)[0]
    # Stress test with all support from the new workflows removed.
    source_count = len(idx)
    small = sim[:, :source_count]
    blind = quick(small[:, :, 0], tuples[:source_count])
    refined = net(small, F.one_hot(sy[:source_count], 4).float(), options, blind)[0]
    return lex, mix, tuple_index(y, options), blind, refined


def choose(lex, mix, target):
    # Optimize useful coverage at <=5% empirical error and <=25% costly calls.
    choices = []
    fallback = []
    for threshold in (0.0, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9):
        slow = lex.amax(1) < threshold
        if int(slow.sum()) * 4 > len(target):
            continue
        p = torch.where(slow[:, None], mix, lex)
        ok = p.argmax(1) == target
        for confidence in (0.5, 0.65, 0.75, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999):
            keep = p.amax(1) >= confidence
            n = int(keep.sum())
            errors = int((keep & ~ok).sum())
            if n >= 20:
                fallback.append(
                    (-errors / n, n, int(ok.sum()), -int(slow.sum()), threshold, confidence)
                )
            if n >= 20 and errors * 20 <= n:
                choices.append(
                    (int(keep.sum()), int(ok.sum()), -int(slow.sum()), threshold, confidence)
                )
    # When infeasible, diagnose the lowest error candidate on independent data.
    return max(choices or fallback)[-2:] if choices or fallback else (0.0, 2.0)


def main():
    meta, queries = pack()
    for b in queries:
        del b["bank"]
    groups = extra()
    for seed in SEEDS:
        st = load(OUT / f"states-{seed}.pt")
        head = restore(seed, -1)
        config = learn(seed, meta, st, head, True, IterativeMemory)
        m = source_model(seed)
        threshold, confidence = choose(*evaluate(groups[:4], meta, st, config, m, seed)[:3])
        lex, mix, target, blind, refined = evaluate(groups[4:], meta, st, config, m, seed)
        slow = lex.amax(1) < threshold
        p = torch.where(slow[:, None], mix, lex)
        wrong = p.argmax(1) != target
        cut, bounds = certificate(p.amax(1), wrong, (confidence,))
        mask = p.amax(1) >= confidence
        stress = torch.where(blind.amax(1, keepdim=True) < threshold, refined, blind)
        stressed = stress.amax(1) >= confidence
        stress_errors = stress.argmax(1) != target
        print(
            json.dumps(
                dict(
                    seed=seed,
                    threshold=threshold,
                    bounds=bounds,
                    stress=[int(stressed.sum()), int((stressed & stress_errors).sum())],
                    cut=cut,
                    slow=int(slow.sum()),
                    by_group=[
                        (int(t.sum()), int((t & e).sum()))
                        for t, e in zip(mask.split(80), wrong.split(80), strict=True)
                    ],
                )
            ),
            flush=True,
        )
        audit(seed, meta, st, (*config, threshold, cut), queries, diagnostic=confidence)


if __name__ == "__main__":
    main()
