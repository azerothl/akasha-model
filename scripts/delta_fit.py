"""Distill frozen five-field posteriors, status meaning and temporal relations."""

import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from event_data import BANK, RELATIONS
from history_fit import DEST, features, memory
from latent_fit import OUT, load
from suffix_fit import restore
from torch.nn import functional as F

from akasha_model.history_fusion import Fusion, NativeStudent

ROOT = Path("runs/delta")


def heads(seed, ds):
    result = {}
    for task, d in ds.items():
        result[task] = {}
        for arm in ("plain", "fusion", "native"):
            state = load(DEST / f"{arm}-{task}-{seed}.pt")
            h = Fusion(d.options, len(state["mean"])).cuda()
            h.load_state_dict(state)
            torch.testing.assert_close(h.options, d.options)
            result[task][arm] = h.eval().requires_grad_(False)
    return result


def student(seed, kind):
    path = DEST / f"student-{seed}.pt" if kind == "old" else ROOT / f"{kind}-{seed}.pt"
    net = NativeStudent().cuda()
    net.load_state_dict(load(path))
    return net.eval()


@torch.no_grad()
def contexts(seed, split, parts, ds, suffix, w):
    state = load(OUT / f"{split}-{seed}.pt")
    vec, ids = load(DEST / f"{split}.pt")
    rows = parts[split]
    result = {}
    for task, d in ds.items():
        ix = [i for i, r in enumerate(rows) if r["workflow"] == task]
        p, z, c = [state[n][ix] for n in ("p", "z", "c")]
        prior = suffix[task](p, z, c, d.scores(p) + w * d.bias)
        result[task] = (ix, vec[ix], ids[ix], prior)
    return result


def train(seed, ds, train_data, readers, mem, kind):
    # The last entries of the existing phrase cache are the bank and connectors.
    words, grams = load(DEST / "phrases.pt")
    labels = torch.tensor([i for i, g in enumerate(RELATIONS) for _ in g], device="cuda")
    bank_n = 6 * len(BANK)
    link = len(words) - len(labels)
    torch.testing.assert_close(words[link - bank_n : link], mem.bank, atol=2e-5, rtol=2e-4)
    net = student(seed, "old").train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, fused=True)
    torch.manual_seed(seed)
    tasks = list(ds)
    for step in range(400):
        task = tasks[step % len(tasks)]
        _, vec, ids, prior = train_data[task]
        i = torch.randint(len(ids), (32,), device="cuda")
        j = torch.randint(link - bank_n, (64,), device="cuda")
        k = torch.randint(bank_n, (48,), device="cuda")
        q = torch.cat((j, link - bank_n + k, torch.arange(link, len(words), device="cuda")))
        h = net(ids[i])
        short = net(grams[q])
        output = torch.cat((h.flatten(0, 1), short))
        target = torch.cat((vec[i].flatten(0, 1), words[q]))
        loss = (
            1
            - (output * target).sum(1).mean()
            + 0.1
            * F.cross_entropy(output @ target.T / 0.04, torch.arange(len(output), device="cuda"))
        )
        if kind == "decision":
            # Use identical conditional scores so that KL measures the residual.
            for arm, weight in (("plain", 1.0), ("fusion", 0.5)):
                head = readers[task][arm]
                teacher = head(features(arm, mem, None, vec[i], None), prior[i])
                pred = head(features(arm, mem, None, h, None), prior[i])
                loss = loss + weight * F.kl_div(
                    pred.log_softmax(1), teacher.softmax(1), reduction="batchmean"
                )
            status, _ = mem.associate(short[64:112])
            loss = loss + 0.15 * F.cross_entropy(status, k % 6)
            loss = loss + 0.12 * F.cross_entropy(mem.relation(short[112:]), labels)
            # Contrast each training statement with its paired opposite, including negations.
            pos = mem.bank[k]
            neg = mem.bank[k ^ 1]
            loss = loss + 0.3 * F.relu(0.1 - (short[64:112] * (pos - neg)).sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    print(seed, kind, float(loss.detach()), flush=True)
    torch.save(net.state_dict(), ROOT / f"{kind}-{seed}.pt")


def main(folder):
    ROOT.mkdir(exist_ok=True, parents=True)
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        suffix = restore(seed, ds)
        train_data = contexts(seed, "train", parts, ds, suffix, old["weight"])
        mem = memory(seed, ds)
        readers = heads(seed, ds)
        for kind in ("control", "decision"):
            train(seed, ds, train_data, readers, mem, kind)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
