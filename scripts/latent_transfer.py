"""Adapt to a new workflow with five linked labels derived from external intents."""

import json
import random

import torch
from coherent_fit import attach, base, chunks, source_model
from ground_fit import Weights, train
from latent_fit import fit, load
from latent_prepare import OUT, SEEDS, inputs
from latent_semantic import clinc

from akasha_model.coherent import JointDecoder, error_risk, fit_success
from akasha_model.hybrid_bench import predict
from akasha_model.latent_joint import evidence, predict_tuple

# Domain, operation, external commitment, sensitive account, schedule.
INTENTS = {
    "flight_status": (0, 0, 0, 0, 1),
    "book_flight": (0, 1, 1, 1, 1),
    "car_rental": (0, 2, 1, 1, 1),
    "balance": (1, 0, 0, 1, 0),
    "freeze_account": (1, 1, 1, 1, 0),
    "credit_limit_change": (1, 2, 1, 1, 0),
    "meeting_schedule": (2, 0, 0, 1, 1),
    "schedule_meeting": (2, 1, 1, 1, 1),
    "calendar_update": (2, 2, 1, 1, 1),
    "restaurant_reviews": (3, 0, 0, 0, 0),
    "restaurant_reservation": (3, 1, 1, 1, 1),
    "meal_suggestion": (3, 2, 0, 0, 0),
    "time": (4, 0, 0, 0, 0),
    "alarm": (4, 1, 0, 0, 1),
    "timer": (4, 2, 0, 0, 1),
}


def row(text, intent):
    qs = []
    for name, values, y in zip(
        ("domain", "route", "commitment", "account", "time_related"),
        (
            ["travel", "bank", "calendar", "dining", "clock"],
            ["lookup", "primary", "other"],
            None,
            None,
            None,
        ),
        INTENTS[intent],
        strict=True,
    ):
        q = dict(
            id=name,
            instructions="Classify " + name,
            label=y,
            target=[float(j == y) for j in range(len(values) if values else 2)],
        )
        if values:
            q.update(type="choice", options=[dict(name=s) for s in values])
        else:
            q.update(type="noul", criteria={"false": "No", "true": "Yes"})
        qs.append(q)
    return dict(workflow="intent_routing", context={"utterance": text}, questions=qs)


def main():
    seen = set()
    rows = {}
    for split in ("test", "validation", "train"):
        pairs = [(s, k) for s, k in clinc(split) if k in INTENTS and s.casefold() not in seen]
        rows[split] = [row(s, k) for s, k in pairs]
        seen.update(s.casefold() for s, k in pairs)
    print(json.dumps({k: len(v) for k, v in rows.items()}), flush=True)
    random.Random(351).shuffle(rows["train"])
    bs = {k: attach(chunks(r, 8, 1), r, 8, 1) for k, r in rows.items()}
    y = {
        k: torch.tensor([[q["label"] for q in r["questions"]] for r in group], device="cuda")
        for k, group in rows.items()
    }
    d = JointDecoder(rows["train"], "cuda")
    for seed in SEEDS:
        m = source_model(seed)
        v = base().cuda()
        v.load_state_dict(load(OUT / f"v0-{seed}.pt"))
        v.set_temperature(torch.ones(3))
        v.train()
        train(v, bs["train"].copy(), seed, 300, Weights(coherence=0))
        v.eval()
        with torch.no_grad():
            x = {
                k: tuple(
                    torch.cat(ts)
                    for ts in zip(*(evidence(m, inputs(b)) for b in batches), strict=True)
                )
                for k, batches in bs.items()
            }
        w = load(OUT / f"latent-{seed}.pt")["weight"]
        # Mirror the shuffled minibatch order used by hybrid_bench.train.
        rng = random.Random(seed)
        batches = list(torch.arange(len(y["train"]), device="cuda").split(8))
        schedule = []
        while len(schedule) < 300:
            rng.shuffle(batches)
            schedule.extend(batches)
        net = fit(d, x["train"], y["train"], w, seed, steps=300, schedule=schedule)
        large = fit(d, x["train"], y["train"], w, seed, steps=300)
        with torch.no_grad():
            for arm in ("v0", "v0_joint", "joint", "latent", "large"):
                results = {}
                for split in ("validation", "test"):
                    p, z, c = x[split]
                    if arm.startswith("v0"):
                        vprob = torch.cat(
                            [predict(v, inputs(b)).softmax(-1) for b in bs[split]]
                        ).reshape(-1, 5, 5)
                        prob, pred = vprob.max(-1)
                        mass = prob.prod(-1)
                        if arm == "v0_joint":
                            pred, mass = d.decode(d.scores(vprob), w)
                    elif arm == "joint":
                        pred, mass = d.decode(d.scores(p), w)
                    else:
                        pred, mass = predict_tuple(
                            d, p, (net if arm == "latent" else large)(p, z, c), w, 1.0
                        )
                    results[split] = (pred == y[split], mass)
                correct, t = results["validation"]
                params = fit_success(t, correct.all(1))
                hits, mass = results["test"]
                risk = error_risk(mass, params)
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            arm=arm,
                            exact=float(hits.all(1).float().mean()),
                            field=float(hits.float().mean()),
                            risk=float(risk.mean()),
                            brier=float(((risk - (~hits.all(1)).float()) ** 2).mean()),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
