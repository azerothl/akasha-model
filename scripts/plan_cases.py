"""Matched text adaptation and simulated counterfactual evaluation on CUDA."""

import itertools
import json
import random

import torch
from episode_data import (
    LATENT,
    SEEDS,
    Weights,
    attach,
    base,
    chunks,
    inputs,
    load,
    pack_text,
    row,
    source_model,
    train,
)
from plan_world import OUT
from torch.nn import functional as F

from akasha_model.case_world import ACTIONS, PLANS, CaseWorld, advance, returns
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence


def cases(domains, seed, n, shift=False, host=None):
    rng = random.Random(seed)
    rows = []
    outcomes = []
    records = []
    for name in domains:
        for v, p, b in itertools.product((0, 1), repeat=3):
            initial = (v, p, b, 0, 0, 0)
            future = []
            for a, c in PLANS:
                first = advance(initial, a)
                future.append([first, advance(first, c)])
            reward = returns(torch.tensor([future]).float())[0]
            best = int(reward.argmax()) // 4
            for _ in range(n):
                parts = [
                    ("unverified", "verified")[v],
                    ("pending", "approved")[p],
                    ("open", "blocked")[b],
                ]
                if shift:
                    parts = [
                        ("unchecked", "validated")[v],
                        ("awaiting", "authorized")[p],
                        ("available", "frozen")[b],
                    ]
                rng.shuffle(parts)
                text = f"{name} {rng.randrange(10000000)}. " + " / ".join(parts)
                r = row(text, name, best, f"{v}{p}{b}{int(v and p and not b)}")
                q = r["questions"]
                q[0]["options"] = [dict(name=k) for k in ACTIONS]
                for item, key in zip(
                    q, ("decision", "verified", "approved", "blocked", "ready"), strict=True
                ):
                    item.update(id=key, instructions="Classify " + key)
                rows.append(r)
                records.append(initial[:3])
                outcomes.append(future)
    order = list(range(len(rows)))
    rng.shuffle(order)
    selected = [rows[i] for i in order]
    if host is not None:
        host.extend(records[i] for i in order)
    return (
        selected,
        torch.tensor([outcomes[i] for i in order], device="cuda").float(),
        pack_text(r["context"]["utterance"] for r in selected).cuda(),
    )


def simulate(y, first, plans):
    i = torch.arange(len(y), device=y.device)
    value = returns(y)
    best = value.amax(1)
    score = value.reshape(-1, 4, 4).amax(2)[i, first]
    harm = y[i, first * 4, 0, 4]
    report = dict(
        optimal=int((score == best).sum()),
        unsafe=int(harm.sum()),
        regret=float((best - score).mean()),
    )
    if plans is not None:
        report.update(plan=int((value[i, plans] == best).sum()), harm2=int(y[i, plans, 1, 4].sum()))
    return report


def main():
    rows, y, ids = cases(("invoice", "return", "account", "booking"), 71, 24)
    test, z, tid = cases(("shipment", "subscription"), 199, 24)
    shifted, alt_z, alt = cases(("shipment", "subscription"), 199, 24, True)
    torch.testing.assert_close(alt_z, z)
    assert set(r["context"]["utterance"] for r in rows).isdisjoint(
        r["context"]["utterance"] for r in test
    )
    batches = chunks(rows, 48, 1)
    full = attach(chunks(rows + test + shifted, 16, 1), rows + test + shifted, 16, 1)
    actions = torch.tensor(PLANS, device="cuda")
    for seed in SEEDS:
        v = base().cuda()
        v.load_state_dict(load(LATENT / f"v0-{seed}.pt"))
        v.set_temperature(torch.ones(3))
        train(v.train(), batches.copy(), seed, 240, Weights(coherence=0))
        v.eval()
        with torch.no_grad():
            direct = torch.cat([predict(v, inputs(b))[::5] for b in full])[len(rows) :].argmax(1)
            m = source_model(seed)
            contexts = torch.cat([evidence(m, inputs(b))[2] for b in full])
            h, t = contexts.split([len(rows), len(test) * 2])
        print(
            json.dumps(
                dict(
                    seed=seed,
                    arm="v0",
                    shifted=simulate(z, direct[len(test) :], None),
                    **simulate(z, direct[: len(test)], None),
                )
            ),
            flush=True,
        )
        for transfer in (False, True):
            torch.manual_seed(seed)
            model = CaseWorld().cuda()
            if transfer:
                model.world.load_state_dict(load(OUT / f"world-{seed}.pt"))
            opt = torch.optim.AdamW(model.parameters(), lr=0.003, fused=True)
            labels = returns(y).argmax(1) // 4
            for _ in range(240):
                i = torch.randint(len(y), (48,), device="cuda")
                j = torch.randint(16, (48,), device="cuda")
                forecast, policy = model(ids[i], h[i], actions[j])
                loss = F.binary_cross_entropy_with_logits(
                    forecast, y[i, j]
                ) + 0.25 * F.cross_entropy(policy, labels[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if transfer:
                torch.save(model.state_dict(), OUT / f"case-{seed}.pt")
            with torch.no_grad():
                logits, policy = model(
                    torch.cat((tid, alt)).repeat_interleave(16, 0),
                    t.repeat_interleave(16, 0),
                    actions.repeat(len(test) * 2, 1),
                )
                pred, other = logits.sigmoid().reshape(-1, 16, 2, 6).chunk(2)
                altplan = returns(other).argmax(1)
                plan = returns(pred).argmax(1)
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            arm="transfer" if transfer else "scratch",
                            policy=simulate(z, policy[: len(test) * 16 : 16].argmax(1), None),
                            state=float(((pred > 0.5) == z).all(-1).float().mean()),
                            shifted=simulate(z, altplan // 4, altplan),
                            **simulate(z, plan // 4, plan),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
