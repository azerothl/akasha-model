"""Time three-member ensembles with cached demonstrations and one query per graph."""

import json
from time import perf_counter

import numpy as np
import torch
from episode_audit import representation, restore, risk, tuple_index
from episode_data import (
    OUT,
    SEEDS,
    UNKNOWN,
    attach,
    base,
    chunks,
    inputs,
    load,
    source_model,
    splits,
)
from latent_latency import Replay
from torch.nn import functional as F

from akasha_model.episode import similarities, sparse_terms
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence, joint


def pack():
    rows, _ = splits()
    meta = load(OUT / "meta.pt")
    result = []
    for i, k in enumerate(UNKNOWN):
        for j, b in enumerate(attach(chunks(rows[k], 1, 1), rows[k], 1, 1)):
            b = inputs(b)
            for name in ("input_ids", "attention_mask"):
                b[name] = F.pad(b[name], (0, 384 - b[name].shape[1]))
            result.append(
                dict(b, ids=meta[k]["ids"][j : j + 1], bank=torch.tensor([i], device="cuda"))
            )
    return meta, result


def build(meta):
    terms = sparse_terms(meta["train"]["ids"])
    idf = ((1 + len(terms)) / (1 + terms.sum(0))).log()
    reference = F.normalize(terms * idf)
    models = []
    for seed in SEEDS:
        source = source_model(seed)
        v = base().cuda().eval()
        v.load_state_dict(load(OUT / f"v0-{seed}.pt"))
        head = restore(seed, -1)
        options = head[2].options
        states = load(OUT / f"states-{seed}.pt")
        banks = []
        for domain in UNKNOWN:
            key = "support_" + domain
            rep = representation(
                head, {k: t[:16] for k, t in states[key].items()}, meta[key]["ids"][:16], idf
            )[2]
            labels = tuple_index(meta[key]["labels"][:16], options)
            banks.append((*rep, F.one_hot(labels, len(options)).float()))
        models.append((source, v, head, tuple(torch.stack(t) for t in zip(*banks, strict=True))))
    return models, idf, reference, options


def make(name, models, idf, reference, options, cfg):
    n = int(name[7:]) if name.startswith("context") else 0

    def forward(b):
        probs = []
        sims = []
        novelty = []
        for source, v, head, bank in models:
            if name in ("v0", "lexical16"):
                p = predict(v, b).softmax(-1)[None]
                scores = (
                    p.clamp_min(1e-12).log()[:, torch.arange(5, device=p.device), options].sum(-1)
                )
                prob = scores.softmax(1)
                if name == "lexical16":
                    query = F.normalize(sparse_terms(b["ids"]) * idf)
                    keys = bank[0].index_select(0, b["bank"])[0]
                    labels = bank[-1].index_select(0, b["bank"])[0]
                    w = cfg["baseline"]
                    votes = (query @ keys.T * w[0]).softmax(1) @ labels
                    prob = torch.lerp(prob, votes, w[-1].sigmoid())
                probs.append(prob)
                continue
            p, z, c = evidence(source, b)
            if name == "mixed":
                net, _, d, w = head
                (delta, a), _ = net(p, z, c, b["ids"])
                probs.append(joint(d, p, delta, w + a)[0].softmax(1))
                continue
            prior, concept, rep = representation(head, dict(p=p, z=z, c=c), b["ids"], idf)
            novelty.append(1 - (rep[0] @ reference.T).amax(1))
            prob = ((prior + concept) * 0.5).softmax(1)
            if n:
                *support, onehot = [t.index_select(0, b["bank"])[0, :n] for t in bank]
                sim = similarities(rep, support)
                sims.append(sim)
                w = cfg["weights"]
                prob = torch.lerp(prob, (sim @ w[:-1]).softmax(1) @ onehot, w[-1].sigmoid())
            probs.append(prob)
        probs = torch.stack(probs)
        avg = probs.mean(0)
        if name.startswith("context"):
            ep = dict(novelty=torch.stack(novelty), sim=torch.stack(sims) if n else None)
            score = risk(ep, probs, n, cfg[n]["params"])
            keep = score <= cfg[n]["cut"]
        else:
            score = 1 - avg.max(1).values
            keep = torch.ones_like(score)
        return torch.cat((options[avg.argmax(1)].float().flatten(), score, keep.float()))

    return forward


@torch.inference_mode()
def measure(meta, queries):
    cfg = load(OUT / "memory.pt")
    args = build(meta)
    names = ["v0", "mixed", "context0", "context4", "context16", "lexical16"]
    calls = {}
    for name in names:
        fn = make(name, *args, cfg)
        graph = Replay(fn, queries[0])
        for b in queries[::15]:
            torch.testing.assert_close(graph(b), fn(b).cpu(), atol=1e-5, rtol=1e-5)
        calls[name] = graph
    times = {k: [] for k in names}
    hits = {k: 0 for k in names}
    y = torch.cat([meta[k]["labels"] for k in UNKNOWN]).cpu()
    for i in range(-32, len(queries)):
        b = queries[i]
        j = i % len(names)
        for name in names[j:] + names[:j]:
            t = perf_counter()
            out = calls[name](b)
            if i >= 0:
                times[name].append((perf_counter() - t) * 1000)
                hits[name] += int(torch.equal(out[:5], y[i]))
    print(
        json.dumps(
            dict(hits=hits, ms={k: np.percentile(v, [50, 95]).tolist() for k, v in times.items()})
        )
    )


if __name__ == "__main__":
    measure(*pack())
