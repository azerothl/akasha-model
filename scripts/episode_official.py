"""Fit demonstration weights to official validation tuples, freezing V0 and NCM."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import (
    SEEDS,
    attach,
    chunks,
    components,
    decoders,
    inputs,
    partitions,
)
from episode_audit import tuple_index
from torch.nn import functional as F

from akasha_model.coherent import signature
from akasha_model.episode import memory, sparse_terms
from akasha_model.grounded import provenance
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence


@torch.no_grad()
def prepare(seed, parts):
    v, m, _, old, _ = components(seed)
    ds = decoders(parts["train"])
    result = {}
    for task, d in ds.items():
        rows = {k: [r for r in parts[k] if r["workflow"] == task] for k in ("train", "cal", "test")}
        if any(signature(r) != d.schema for group in rows.values() for r in group):
            raise ValueError("unrecognized schema")
        support = rows["train"]
        t = torch.Generator().manual_seed(seed)
        index = torch.randperm(len(support), generator=t)[:160].reshape(10, 16).cuda()
        examples = support + rows["cal"] + rows["test"]
        b = [inputs(x) for x in attach(chunks(examples, 8, 1), examples, 8, 1)]
        p, z, c = [torch.cat(items) for items in zip(*(evidence(m, x) for x in b), strict=True)]
        v0 = torch.cat(
            [F.pad(predict(v, x).softmax(-1), (0, 5 - x["marker_mask"].size(1))) for x in b]
        ).reshape_as(p)
        y = torch.tensor([[q["label"] for q in r["questions"]] for r in examples], device="cuda")
        tokens = sparse_terms(torch.stack([provenance(r["context"]) for r in examples]).cuda())
        n = len(support)
        terms = F.normalize(tokens * ((1 + n) / (1 + tokens[:n].sum(0))).log())
        matrices = []
        for x in (terms, F.normalize(c), F.normalize(z.flatten(1))):
            matrices.append(x[n:] @ x[:n].T)
        sim = torch.stack(matrices, -1)
        result[task] = dict(
            sim=sim,
            index=index,
            y=tuple_index(y, d.options),
            offset=n,
            cal=len(rows["cal"]),
            joint=d.scores(p[n:]) + old["weight"] * d.bias,
            v0=d.scores(v0[n:]),
        )
    return result


def examples(t, arm, n, draw, cal):
    idx = t["index"][draw, :n]
    q = slice(None, t["cal"]) if cal else slice(t["cal"], None)
    sim = t["sim"][q][:, idx]
    if arm == "v0":
        sim = sim[:, :, :1]
    return t[arm][q], sim, t["y"][idx], t["y"][t["offset"] :][q]


def main(folder):
    parts = partitions(folder)
    for seed in SEEDS:
        tasks = prepare(seed, parts)
        for arm in ("joint", "v0"):
            for n in (4, 16):
                w = torch.tensor(
                    [5.0, 1.0, 1.0, -4.0] if arm == "joint" else [5.0, -4.0],
                    device="cuda",
                    requires_grad=True,
                )
                opt = torch.optim.Adam([w], lr=0.15)
                train = [examples(t, arm, n, i, True) for t in tasks.values() for i in range(2)]
                for _ in range(60):
                    loss = 0.0
                    for x, sim, labels, y in train:
                        p = memory(x, sim, labels, w)
                        loss = loss - p.gather(1, y[:, None]).clamp_min(1e-10).log().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    draws = []
                    for draw in range(2, 10):
                        hits = base = changed = 0
                        for t in tasks.values():
                            x, sim, labels, y = examples(t, arm, n, draw, False)
                            pred = memory(x, sim, labels, w).argmax(1)
                            hits += int((pred == y).sum())
                            base += int((x.argmax(1) == y).sum())
                            changed += int((x.argmax(1) != pred).sum())
                        draws.append([base, hits, changed])
                    print(
                        json.dumps(
                            dict(seed=seed, arm=arm, n=n, share=float(w[-1].sigmoid()), draws=draws)
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
