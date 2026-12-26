"""Train two free-running transitions on observed multi-horizon process windows."""

import json
import sys

import torch
from adaptive_official import SEEDS
from cascade_data import CUTS
from foresight_data import ROOT, forecast_at, traces
from latent_fit import load
from scaleup_fit import ROOT as PREVIOUS
from scaleup_fit import trained
from semantic_data import embed
from torch.nn import functional as F

from akasha_model.foresight import Rollout, rollout_loss
from akasha_model.history_fusion import trigrams
from akasha_model.scaleup import schedule
from akasha_model.stream_forecast import NextContext

ORIGINS = ("scale", "compact")


def dynamics(seed, origin):
    first = NextContext().cuda()
    first.load_state_dict(load(PREVIOUS / f"{origin}-{seed}.pt")["forecast"])
    return Rollout(first).cuda()


def frozen(seed, origin):
    model = dynamics(seed, origin)
    model.load_state_dict(load(ROOT / f"roll-{origin}-{seed}.pt"))
    return model.eval().requires_grad_(False)


def pack(rows, targets):
    texts = sorted({v for x, _ in rows for v in x})
    lookup = {v: i for i, v in enumerate(texts)}
    ids = torch.tensor([trigrams(t, 64) for t in texts], device="cuda")
    x = torch.tensor([[lookup[v] for v in seq] for seq, _ in rows], device="cuda")
    y = torch.tensor(
        [[targets.get(v, -1 if v is None else -2) for v in labels] for _, labels in rows],
        device="cuda",
    )
    return ids, x, y


def domains():
    for name in ("loans", "fines", "incidents"):
        with (ROOT / f"{name}.jsonl").open(encoding="utf8") as f:
            rows = [json.loads(line) for line in f]
        future = sorted({v for _, labels in rows for v in labels if v is not None})
        targets = {v: i for i, v in enumerate(future)}
        table = embed(future)
        z = torch.stack([table[t] for t in future])
        yield (*pack(rows, targets), F.normalize(z - z.mean(0), dim=-1), targets)


@torch.no_grad()
def audit(seed, origin, encoder, model, bank, targets, rows):
    ids, x, y = pack(rows, targets)
    seq = encoder(ids)[x]
    pred = model(seq)
    direct = pred[:, 0]
    torch.testing.assert_close(direct, model.first(seq))
    # Stronger baseline: decode the best pair, encode its text like an
    # observation, slide the window and apply the original forecaster again.
    codes = encoder(torch.tensor([trigrams(t, 64) for t in targets], device="cuda"))
    auto = [direct]
    for _ in range(2):
        guess = (auto[-1] @ bank.T).argmax(-1)
        seq = torch.cat((seq[:, 1:], codes[guess, None]), 1)
        auto.append(model.first(seq))
    for k, out in (
        ("persistence", direct[:, None].expand_as(pred)),
        ("greedy", torch.stack(auto, 1)),
        ("roll", pred),
    ):
        top = (out @ bank.T).argmax(-1)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    origin=origin,
                    predictor=k,
                    n=(y != -1).sum(0).tolist(),
                    unseen=(y == -2).sum(0).tolist(),
                    hits=(top == y).sum(0).tolist(),
                    complete=int((top == y).all(1).sum()),
                )
            ),
            flush=True,
        )


def main(audit_only=False):
    data = list(domains())
    held = []
    for events in traces("loans"):
        if len(events) >= 6 and CUTS[3] <= events[5][0] and events[5][0] + 48 * 3600 < CUTS[4]:
            row = forecast_at(events, events[5][0], CUTS[4])
            if row:
                held.append(row)
    for seed in SEEDS:
        for origin in ORIGINS:
            net = trained(seed, origin).requires_grad_(False)
            if audit_only:
                audit(seed, origin, net, frozen(seed, origin), *data[0][-2:], held)
                continue
            torch.manual_seed(seed)
            model = dynamics(seed, origin)
            opt = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=0.002, fused=True
            )
            batches = [(net(ids), x, y, bank) for ids, x, y, bank, _ in data]
            for domain, idx in schedule([len(d[1]) for d in batches], seed):
                table, x, y, bank = batches[domain]
                idx = idx.cuda()
                loss = rollout_loss(model(table[x[idx]]), y[idx], bank)
                opt.zero_grad()
                loss.backward()
                opt.step()
            assert torch.isfinite(loss)
            torch.save(model.state_dict(), ROOT / f"roll-{origin}-{seed}.pt")
            audit(seed, origin, net, model.eval(), *data[0][-2:], held)


if __name__ == "__main__":
    main("--audit" in sys.argv[1:])
