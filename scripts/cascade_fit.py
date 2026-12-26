"""Continue decision distillation on ordered block representations and temporal updates."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from delta_fit import contexts, heads, student
from event_data import BANK, RELATIONS
from history_fit import DEST, features, memory
from latent_fit import load
from suffix_fit import restore
from torch.nn import functional as F

from akasha_model.cascade import ContextStudent, temporal_loss

ROOT = Path("runs/cascade")


def restore_student(seed, kind):
    net = ContextStudent(student(seed, "decision")).cuda()
    net.load_state_dict(load(ROOT / f"{kind}-{seed}.pt"))
    return net.eval()


def train(seed, mem, data, readers, kind):
    torch.manual_seed(seed)
    net = ContextStudent(student(seed, "decision")).cuda()
    words, grams = load(DEST / "phrases.pt")
    labels = torch.tensor([i for i, g in enumerate(RELATIONS) for _ in g], device="cuda")
    bank_n = 6 * len(BANK)
    link = len(words) - len(labels)
    start = link - bank_n
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.002, fused=True)
    tasks = list(data)
    for step in range(400):
        t = tasks[step % len(tasks)]
        _, vec, ids, prior = data[t]
        i = torch.randint(len(ids), (32,), device="cuda")
        h = net(ids[i])
        loss = 1 - (h * vec[i]).sum(-1).mean()
        for arm, weight in (("plain", 1.0), ("fusion", 0.5)):
            head = readers[t][arm]
            teacher = head(features(arm, mem, None, vec[i], None), prior[i])
            pred = head(features(arm, mem, None, h, None), prior[i])
            loss = loss + weight * F.kl_div(
                pred.log_softmax(1), teacher.softmax(1), reduction="batchmean"
            )
        k = torch.randint(bank_n, (48,), device="cuda")
        other = torch.randint(len(BANK), (48,), device="cuda") * 6 + (
            (k % 6) ^ torch.randint(2, (48,), device="cuda")
        )
        r = torch.randint(len(labels), (48,), device="cuda")
        triplets = torch.stack((start + k, link + r, start + other), 1)
        events = net(grams[triplets])
        extra = torch.randint(start, (64,), device="cuda")
        loss = loss + 1 - (net(grams[extra]) * words[extra]).sum(-1).mean()
        loss = loss + 1 - (events * words[triplets]).sum(-1).mean()
        loss = loss + 0.1 * F.cross_entropy(mem.associate(events[:, 0])[0], k % 6)
        if kind == "temporal":
            loss = loss + 0.2 * temporal_loss(
                mem, events, torch.stack((k % 6, other % 6), 1), labels[r]
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    print(
        seed,
        kind,
        sum(p.numel() for p in net.parameters() if p.requires_grad),
        float(loss.detach()),
        flush=True,
    )
    torch.save(net.state_dict(), ROOT / f"{kind}-{seed}.pt")


def main(folder):
    ROOT.mkdir(parents=True, exist_ok=True)
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        data = contexts(seed, "train", parts, ds, restore(seed, ds), old["weight"])
        mem = memory(seed, ds)
        readers = heads(seed, ds)
        for kind in ("context", "temporal"):
            train(seed, mem, data, readers, kind)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
