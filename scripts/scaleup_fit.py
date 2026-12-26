"""One full pass over verified windows, with matched batches and train-only gain targets."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS, components, decoders, partitions
from delta_fit import contexts, heads, student
from episode_audit import tuple_index
from event_data import BANK, RELATIONS, check_splits
from history_fit import DEST, features, memory
from latent_fit import load
from stream_data import ROOT as PREVIOUS
from stream_data import archive, windows
from stream_fit import process_data, restore_net
from suffix_fit import restore
from torch.nn import functional as F

from akasha_model.scaleup import correction_weights, counterfactual_loss, distill, schedule
from akasha_model.stream_forecast import NextContext, paired_meanings

ROOT = Path("runs/scaleup")
KINDS = ("scale", "order", "gain", "compact")
DIGEST = "6ec2136c607648608655802486df97a866f351668751b7ecbca51e1f8715d522"


def prepare_domains():
    dest = ROOT / "incidents.jsonl"
    traces = 0
    with dest.open("w", encoding="utf8") as f:
        for events in archive(ROOT / "incidents.xes.gz", DIGEST, include_states=True):
            traces += 1
            for sample in windows(events, float("inf")):
                print(json.dumps(sample), file=f)
    print("traces", traces, flush=True)
    return process_data(
        {"loans": PREVIOUS / "loans.jsonl", "fines": PREVIOUS / "fines.jsonl", "incidents": dest}
    )


def initial(seed, kind):
    return student(seed, "decision") if kind == "compact" else restore_net(seed, "joint")


def trained(seed, kind):
    net = initial(seed, kind)
    net.load_state_dict(load(ROOT / f"{kind}-{seed}.pt")["encoder"])
    return net.eval()


@torch.no_grad()
def teachers(rows, data, net, readers, mem):
    output = {}
    wins = losses = 0
    for t, (ix, v, ids, prior) in data.items():
        labels = torch.tensor(
            [[q["label"] for q in rows[j]["questions"]] for j in ix], device="cuda"
        )
        target = tuple_index(labels, readers[t]["plain"].options)
        baseline = net(ids)
        pair = {}
        for arm in ("plain", "fusion"):
            head = readers[t][arm]
            pair[arm] = (
                head(features(arm, mem, None, v, None), prior),
                head(features(arm, mem, None, baseline, None), prior),
            )
        w, win = correction_weights(*pair["plain"], target)
        wins += int(win.sum())
        losses += int((w == 0).sum())
        output[t] = (target, pair)
    print("training E5 corrections and regressions", wins, losses, flush=True)
    return output


def train(seed, kind, mem, readers, data, domains, targets):
    net = initial(seed, kind).train()
    torch.manual_seed(seed)
    forecast = NextContext().cuda()
    forecast.load_state_dict(load(PREVIOUS / f"joint-{seed}.pt")["forecast"])
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in net.parameters() if p.requires_grad],
                "lr": 0.00012 if kind == "compact" else 0.00045,
            },
            {"params": forecast.parameters(), "lr": 0.001},
        ],
        fused=True,
    )
    words, grams = load(DEST / "phrases.pt")
    link = len(words) - sum(map(len, RELATIONS))
    start = link - 6 * len(BANK)
    torch.testing.assert_close(words[start:link], mem.bank, atol=2e-5, rtol=2e-4)
    links = torch.arange(link, len(words), device="cuda").split(list(map(len, RELATIONS)))
    tasks = list(data)
    batches = schedule([len(d[1]) for d in domains], seed)
    for step, (domain, idx) in enumerate(batches):
        keys, x, y, z = domains[domain]
        idx = idx.cuda()
        pred = forecast(net(keys[x[idx]]))
        loss = 0.12 * F.cross_entropy(pred @ z.T / 0.08, y[idx])
        t = tasks[step % len(tasks)]
        ix, v, ids, prior = data[t]
        target, teacher = targets[t]
        i = torch.randint(len(ix), (32,), device="cuda")
        h = net(ids[i])
        loss = loss + 1 - (h * v[i]).sum(-1).mean()
        for arm, scale in (("plain", 1.0), ("fusion", 0.5)):
            scores = readers[t][arm](features(arm, mem, None, h, None), prior[i])
            a, b = teacher[arm]
            loss = loss + scale * distill(
                scores, a[i], b[i], target[i], kind in ("gain", "compact")
            )
        q = torch.randint(start, (64,), device="cuda")
        loss = loss + 1 - (net(grams[q]) * words[q]).sum(-1).mean()
        groups = torch.randperm(len(BANK), device="cuda")[:8]
        labels = torch.arange(6, device="cuda").repeat(8)
        k = groups.repeat_interleave(6) * 6 + labels
        other = groups.roll(1).repeat_interleave(6) * 6 + (labels ^ 1)
        relations = [r[torch.randint(len(r), (48,), device="cuda")] for r in links]
        sample = torch.stack([start + k, start + other, *relations], 1)
        events = net(grams[sample])
        loss = loss + 1 - (events * words[sample]).sum(-1).mean()
        loss = loss + 0.12 * paired_meanings(events[:, 0], labels)
        if kind != "scale":
            loss = loss + 0.25 * counterfactual_loss(
                mem, events[:, 0], events[:, 1], events[:, 2:], labels
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    print(seed, kind, len(batches), float(loss.detach()), flush=True)
    torch.save(
        dict(encoder=net.state_dict(), forecast=forecast.state_dict()), ROOT / f"{kind}-{seed}.pt"
    )


def main(folder):
    check_splits()
    domains = prepare_domains()
    parts = partitions(folder)
    ds = decoders(parts["train"])
    for seed in SEEDS:
        _, _, _, old, _ = components(seed)
        data = contexts(seed, "train", parts, ds, restore(seed, ds), old["weight"])
        mem = memory(seed, ds)
        readers = heads(seed, ds)
        anchors = {}
        for kind in KINDS:
            key = "decision" if kind == "compact" else "joint"
            if key not in anchors:
                anchors[key] = teachers(parts["train"], data, initial(seed, kind), readers, mem)
            train(seed, kind, mem, readers, data, domains, anchors[key])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
