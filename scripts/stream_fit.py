"""Continue the contextual adapter with real future contexts and multilingual opposition pairs."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from cascade_fit import restore_student
from delta_fit import contexts, heads
from event_data import BANK, RELATIONS, check_splits
from history_fit import DEST, features, memory
from latent_fit import load
from semantic_data import embed
from stream_data import ROOT
from suffix_fit import restore
from torch.nn import functional as F

from akasha_model.cascade import temporal_loss
from akasha_model.history_fusion import trigrams
from akasha_model.stream_forecast import NextContext, paired_meanings

KINDS = ("replay", "process", "multi", "joint")


def restore_net(seed, kind):
    net = restore_student(seed, "context")
    state = load(ROOT / f"{kind}-{seed}.pt")
    net.load_state_dict(state["encoder"])
    return net.eval()


def process_data(sources=None):
    batches = []
    for domain, path in (sources or {k: ROOT / f"{k}.jsonl" for k in ("loans", "fines")}).items():
        with path.open(encoding="utf8") as f:
            rows = [json.loads(line) for line in f]
        texts = sorted({v for x, _ in rows for v in x})
        future = sorted({y for _, y in rows})
        lookup = {v: i for i, v in enumerate(texts)}
        targets = {v: i for i, v in enumerate(future)}
        table = embed(future)
        keys = torch.tensor([trigrams(t, 64) for t in texts], device="cuda")
        x = torch.tensor([[lookup[v] for v in seq] for seq, _ in rows], device="cuda")
        y = torch.tensor([targets[v] for _, v in rows], device="cuda")
        z = torch.stack([table[t] for t in future])
        batches.append((keys, x, y, F.normalize(z - z.mean(0), dim=-1)))
        print(domain, len(rows), len(texts), len(future), flush=True)
    return batches


def train(seed, kind, mem, readers, data, domains):
    net = restore_student(seed, "context").train()
    torch.manual_seed(seed)
    predictor = NextContext().cuda()
    params = [p for p in net.parameters() if p.requires_grad] + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=0.001, fused=True)
    words, grams = load(DEST / "phrases.pt")
    rel = torch.tensor([i for i, g in enumerate(RELATIONS) for _ in g], device="cuda")
    link = len(words) - len(rel)
    start = link - len(BANK) * 6
    tasks = list(data)
    for step in range(300):
        t = tasks[step % len(tasks)]
        ix, v, ids, prior = data[t]
        i = torch.randint(len(ix), (24,), device="cuda")
        h = net(ids[i])
        loss = 1 - (h * v[i]).sum(-1).mean()
        for arm, weight in (("plain", 1.0), ("fusion", 0.5)):
            head = readers[t][arm]
            teacher = head(features(arm, mem, None, v[i], None), prior[i])
            pred = head(features(arm, mem, None, h, None), prior[i])
            loss = loss + weight * F.kl_div(
                pred.log_softmax(1), teacher.softmax(1), reduction="batchmean"
            )
        j = torch.randint(start, (64,), device="cuda")
        loss = loss + 1 - (net(grams[j]) * words[j]).sum(-1).mean()
        # Draw once per arm even when its auxiliary loss is off.
        keys, x, y, z = domains[step % 2]
        idx = torch.randint(len(x), (64,), device="cuda")
        groups = torch.randperm(len(BANK), device="cuda")[:8]
        labels = torch.arange(6, device="cuda").repeat(8)
        k = groups.repeat_interleave(6) * 6 + labels
        r = torch.randint(len(rel), (48,), device="cuda")
        other = groups.roll(1).repeat_interleave(6) * 6 + (labels ^ 1)
        if kind in ("process", "joint"):
            forecast = predictor(net(keys[x[idx]]))
            loss = loss + 0.12 * F.cross_entropy(forecast @ z.T / 0.08, y[idx])
        if kind in ("multi", "joint"):
            tri = torch.stack((start + k, link + r, start + other), 1)
            events = net(grams[tri])
            first = events[:, 0]
            loss = loss + 0.12 * paired_meanings(first, labels)
            loss = loss + 0.12 * F.cross_entropy(mem.associate(first)[0], labels)
            loss = loss + 0.08 * temporal_loss(
                mem, events, torch.stack((labels, labels ^ 1), 1), rel[r]
            )
            loss = loss + 1 - (events * words[tri]).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    print(seed, kind, float(loss.detach()), flush=True)
    torch.save(
        dict(
            encoder=net.state_dict(),
            forecast=predictor.state_dict() if kind in ("process", "joint") else None,
        ),
        ROOT / f"{kind}-{seed}.pt",
    )


def main(folder):
    check_splits()
    domains = process_data()
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        data = contexts(seed, "train", parts, ds, restore(seed, ds), old["weight"])
        mem = memory(seed, ds)
        readers = heads(seed, ds)
        for kind in KINDS:
            train(seed, kind, mem, readers, data, domains)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
