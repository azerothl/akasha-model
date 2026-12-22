"""Learn the choice of trajectory on source windows. Audit on later loan cases."""

import json
from dataclasses import dataclass

import torch
from adaptive_official import SEEDS
from branch_native import ROOT
from cascade_data import CUTS
from foresight_data import forecast_at, traces
from foresight_roll import ORIGINS, domains, frozen, pack
from latent_fit import load
from refeed_roll import ROOT as PREVIOUS
from scaleup_fit import trained
from torch.nn import functional as F

from akasha_model.branch import Trajectories, gain_target
from akasha_model.history_fusion import trigrams
from akasha_model.scaleup import schedule


@dataclass
class Forecast:
    model: Trajectories
    bank: torch.Tensor
    codes: torch.Tensor
    compact: bool

    def __call__(self, x):
        return self.model.pooled(x, self.bank, self.codes, self.compact)

    def switches(self, x):
        return self.model(x, self.bank, self.codes)[1]


def adaptive(seed, origin, roll):
    model = Trajectories(roll.first).cuda()
    model.gate.load_state_dict(load(ROOT / f"gate-{origin}-{seed}.pt"))
    state = load(PREVIOUS / f"feedback-{origin}-{seed}.pt")
    return Forecast(
        model.eval().requires_grad_(False),
        bank=state["bank"],
        codes=state["codes"],
        compact=origin == "compact",
    )


@torch.no_grad()
def audit(rows, model, encoder, seed, origin, bank, codes, targets):
    ids, x, y = pack(rows, targets)
    seq = encoder(ids)[x]
    direct, single, multiple, _ = model.paths(seq, bank, codes)
    adaptive, use = model(seq, bank, codes)
    for name, pred in (("greedy", single), ("multi", multiple), ("adaptive", adaptive[:, 1:])):
        forecast = torch.cat((direct[:, None], pred), 1)
        top = (forecast @ bank.T).argmax(-1)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    origin=origin,
                    predictor=name,
                    n=(y != -1).sum(0).tolist(),
                    hits=(top == y).sum(0).tolist(),
                    complete=int((top == y).all(1).sum()),
                    switched=int(use.sum()),
                )
            ),
            flush=True,
        )


def main():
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
            torch.manual_seed(seed)
            model = Trajectories(frozen(seed, origin).first).cuda()
            opt = torch.optim.AdamW(model.gate.parameters(), lr=0.005, fused=True)
            batches = []
            for ids, x, y, bank, targets in data:
                grams = torch.tensor([trigrams(t, 64) for t in targets], device="cuda")
                batches.append((net(ids), x, y, bank, net(grams)))
            samples = []
            for domain, idx in schedule([len(d[1]) for d in batches], seed):
                table, x, y, bank, codes = batches[domain]
                idx = idx.cuda()
                _, single, multi, signals = model.paths(table[x[idx]], bank, codes)
                target, weight = gain_target(single, multi, y[idx, 1:], bank)
                samples.append((signals, target, weight))
            features, labels, costs = (torch.cat(z) for z in zip(*samples, strict=True))
            for idx in torch.randperm(len(labels), device="cuda").split(512):
                loss = F.binary_cross_entropy_with_logits(
                    model.gate(features[idx]).flatten(), labels[idx], weight=costs[idx]
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                choose = model.gate(features).flatten() > 0
                print(
                    "train",
                    seed,
                    origin,
                    int(choose.sum()),
                    float(((2 * labels - 1) * costs * choose).sum()),
                    flush=True,
                )
            assert torch.isfinite(loss)
            torch.save(model.gate.state_dict(), ROOT / f"gate-{origin}-{seed}.pt")
            audit(held, model.eval(), net, seed, origin, *batches[0][-2:], data[0][-1])


if __name__ == "__main__":
    main()
