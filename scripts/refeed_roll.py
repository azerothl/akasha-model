"""Learn closed-loop context prediction on the existing chronological train windows."""

import json
import sys
from functools import partial
from pathlib import Path

import torch
from adaptive_official import SEEDS
from cascade_data import CUTS
from foresight_data import forecast_at, traces
from foresight_roll import ORIGINS, domains, frozen, pack
from latent_fit import load
from scaleup_fit import trained

from akasha_model.history_fusion import trigrams
from akasha_model.refeed import Feedback, feedback_loss
from akasha_model.scaleup import schedule

ROOT = Path("runs/refeed")


def predictors(origin, seed, roll):
    state = load(ROOT / f"feedback-{origin}-{seed}.pt")
    learned = Feedback(roll.first).cuda()
    learned.adapter.load_state_dict(state["adapter"])
    learned.eval().requires_grad_(False)
    initial = Feedback(roll.first).cuda().eval().requires_grad_(False)
    return {
        label: partial(
            model.pooled,
            bank=state["bank"],
            codes=state["codes"],
            k=k,
            lock_first=label == "locked",
        )
        for label, model, k in (
            ("greedy", initial, 1),
            ("soft", learned, 3),
            ("hard", learned, 1),
            ("locked", learned, 3),
        )
    }


@torch.no_grad()
def audit(seed, origin, encoder, model, bank, codes, rows, targets, stage):
    ids, x, y = pack(rows, targets)
    seq = encoder(ids)[x]
    for k in (1, 3):
        out = model(seq, bank, codes, k, lock_first=stage == "locked")
        top = (out @ bank.T).argmax(-1)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    origin=origin,
                    predictor=f"{stage}-{k}",
                    n=(y != -1).sum(0).tolist(),
                    unseen=(y == -2).sum(0).tolist(),
                    hits=(top == y).sum(0).tolist(),
                    complete=int((top == y).all(1).sum()),
                )
            ),
            flush=True,
        )


def main(audit_only=False):
    ROOT.mkdir(exist_ok=True, parents=True)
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
            model = Feedback(frozen(seed, origin).first).cuda()
            batches = []
            for ids, x, y, bank, targets in data:
                grams = torch.tensor([trigrams(t, 64) for t in targets], device="cuda")
                batches.append((net(ids), x, y, bank, net(grams)))
            args = (*batches[0][-2:], held, data[0][-1])
            audit(seed, origin, net, model, *args, "original")
            path = ROOT / f"feedback-{origin}-{seed}.pt"
            if audit_only:
                model.adapter.load_state_dict(load(path)["adapter"])
            else:
                opt = torch.optim.AdamW(model.adapter.parameters(), lr=0.0004, fused=True)
                for domain, idx in schedule([len(d[1]) for d in batches], seed):
                    table, x, y, bank, codes = batches[domain]
                    idx = idx.cuda()
                    loss = feedback_loss(model(table[x[idx]], bank, codes), y[idx], bank)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                assert torch.isfinite(loss)
                torch.save(
                    dict(
                        adapter=model.adapter.state_dict(),
                        bank=torch.cat([b[3] for b in batches]),
                        codes=torch.cat([b[4] for b in batches]),
                    ),
                    path,
                )
            audit(seed, origin, net, model.eval(), *args, "trained")
            audit(seed, origin, net, model, *args, "locked")


if __name__ == "__main__":
    main("--audit" in sys.argv[1:])
