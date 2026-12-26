"""Fit retrieval and relation heads, calibrate on disjoint synthetic cases."""

from pathlib import Path

import torch
from adaptive_official import components
from compact_bench import dispatch
from compact_fit import encode
from episode_audit import logistic
from episode_data import SEEDS, load
from event_data import BANK, RELATIONS, calibration, check_splits, pack, vectors
from semantic_fit import batches, cache
from torch.nn import functional as F

from akasha_model.associative import EventMemory
from akasha_model.case_world import PLANS, returns
from akasha_model.regret import RegretWorld

OUT = Path("runs/orders")


def model(tasks):
    return EventMemory(tasks, len(BANK) * 6).cuda().eval()


def fit(net, table):
    net.bank.copy_(torch.stack([table[w] for group in BANK for w in group]))
    labels = torch.arange(len(net.bank), device="cuda") % 6
    connectors = torch.stack([table[w] for group in RELATIONS for w in group])
    target = torch.tensor([i for i, group in enumerate(RELATIONS) for _ in group], device="cuda")
    opt = torch.optim.AdamW(
        [*net.relation.parameters(), *net.status.parameters()], lr=0.12, fused=True
    )
    for _ in range(240):
        loss = F.cross_entropy(net.status(net.bank), labels) + F.cross_entropy(
            net.relation(connectors), target
        )
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def signal(net, m, rows, flags, y, table, contradiction):
    plans = torch.tensor(PLANS, device="cuda")
    h, gap, known, s = net.remember(encode(rows), pack(rows, table), cache(m, batches(rows))[2])
    rank, k, r = net.select(h, flags, plans, gap, known)
    action = dispatch(net, h, rank, k, plans)
    value = returns(y)
    wrong = value.gather(1, action[:, None]).flatten() < value.amax(1)
    if contradiction:
        wrong = torch.ones_like(wrong)
    return net.diagnostic(r, s), wrong


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    check_splits()
    groups = list(calibration())
    table = vectors([r for r, _, _ in groups])
    for seed in SEEDS:
        _, m, _, _, tasks = components(seed)
        torch.manual_seed(seed)
        net = model(tasks)
        state = load(Path("runs/regret") / f"regret-{seed}.pt")
        assert set(state) == set(RegretWorld(tasks).state_dict())
        net.load_state_dict(state, strict=False)
        fit(net, table)
        parts = [signal(net, m, *g, table, i == len(groups) - 1) for i, g in enumerate(groups)]
        x, y = [torch.cat(items) for items in zip(*parts, strict=True)]
        mu, std, w = logistic(x, y)
        net.calibration[:-1].copy_(w[:-1] / std)
        net.calibration[-1].copy_(w[-1] - (mu * w[:-1] / std).sum())
        print(seed, len(x), int(y.sum()), flush=True)
        torch.save(net.state_dict(), OUT / f"events-{seed}.pt")


if __name__ == "__main__":
    main()
