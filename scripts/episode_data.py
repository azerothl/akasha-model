"""Regenerate V0 and frozen NCM evidence, keeping support disjoint from queries."""

import random
from pathlib import Path

import torch
from adaptive_transfer import (
    GROUPS,
    HELD,
    LATENT,
    SEEDS,
    STEPS,
    TRAIN,
    Weights,
    attach,
    base,
    chunks,
    clinc,
    dataset,
    inputs,
    load,
    pack_text,
    row,
    schedules,
    source_model,
    train,
)

from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence

OUT = Path("runs/episodes")
# New workflow reserved before training. Balance and usage are two status intents.
LEAVE = [
    ("pto_balance", 0, "0001"),
    ("pto_request", 1, "1101"),
    ("pto_request_status", 0, "0101"),
    ("pto_used", 0, "0001"),
]
UNKNOWN = (*HELD, "leave")


def splits():
    rows, aux = dataset()
    raw = {k: clinc(k) for k in ("train", "test")}
    rows["leave"] = [
        row(s, "leave", op, f) for intent, op, f in LEAVE for s, k in raw["test"] if k == intent
    ]
    excluded = {s.casefold() for s, _ in raw["test"]} | {s.casefold() for s, _ in aux}
    for domain in UNKNOWN:
        mapping = (
            LEAVE
            if domain == "leave"
            else [
                (k, 1 if k == "redeem_rewards" else i, f) for i, (k, f) in enumerate(GROUPS[domain])
            ]
        )
        support = []
        for intent, op, f in mapping:
            pool = [s for s, k in raw["train"] if k == intent and s.casefold() not in excluded]
            random.Random(551).shuffle(pool)
            support.append([row(s, domain, op, f) for s in pool[:40]])
        rows["support_" + domain] = [r for group in zip(*support, strict=True) for r in group]
        assert len(rows[domain]) == 120 and len(rows["support_" + domain]) == 160
    # Verify disjointness after sampling so changing the input corpus fails loudly.
    used = {
        r["context"]["utterance"].casefold()
        for key, group in rows.items()
        if not key.startswith("support_")
        for r in group
    }
    for domain in UNKNOWN:
        for record in rows["support_" + domain]:
            text = record["context"]["utterance"].casefold()
            if text in used:
                raise ValueError("Duplicate demonstration or query overlap")
            used.add(text)
    return rows, aux


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, aux = splits()
    bs = {k: attach(chunks(g, 8, 1), g, 8, 1) for k, g in rows.items()}
    meta = {
        k: dict(
            ids=pack_text(r["context"]["utterance"] for r in group),
            labels=torch.tensor([[q["label"] for q in r["questions"]] for r in group]),
            domains=torch.tensor(
                [TRAIN.index(r["workflow"]) if r["workflow"] in TRAIN else -1 for r in group]
            ),
        )
        for k, group in rows.items()
    }
    torch.save(meta, OUT / "meta.pt")
    torch.save((pack_text(s for s, _ in aux), torch.tensor([a for _, a in aux])), OUT / "aux.pt")
    vb = chunks([rows["train"][i] for i in schedules(17)[0].flatten().tolist()], 100, 1)
    for seed in SEEDS:
        v = base().cuda()
        v.load_state_dict(load(LATENT / f"v0-{seed}.pt"))
        v.set_temperature(torch.ones(3))
        v.train()
        train(v, vb.copy(), seed, STEPS, Weights(coherence=0))
        v.eval()
        torch.save(v.state_dict(), OUT / f"v0-{seed}.pt")
        m = source_model(seed)
        with torch.no_grad():
            states = {}
            for k, batches in bs.items():
                p, z, c = [
                    torch.cat(items)
                    for items in zip(*(evidence(m, inputs(b)) for b in batches), strict=True)
                ]
                prob = torch.cat([predict(v, inputs(b)).softmax(-1) for b in batches]).reshape(
                    -1, 5, 4
                )
                states[k] = dict(p=p, z=z, c=c, v0=prob)
            torch.save(states, OUT / f"states-{seed}.pt")
        print(seed, flush=True)


if __name__ == "__main__":
    main()
