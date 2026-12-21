"""Equal-budget workflow mixing and transfer to held-out CLINC intent families."""

import json
import random
from time import perf_counter

import torch
from adaptive_official import LATENT, OUT, SEEDS, load
from coherent_fit import attach, base, chunks, source_model
from coherent_sim import training
from ground_fit import Weights, train
from latent_prepare import inputs
from latent_semantic import clinc
from torch.nn import functional as F

from akasha_model.adaptive_joint import (
    finite_cutoff,
    fit_selector,
    from_correction,
    monotone_success,
    select,
    unfamiliarity,
)
from akasha_model.coherent import JointDecoder, error_risk
from akasha_model.hybrid_bench import predict
from akasha_model.intent_joint import IntentJoint, intent_ids
from akasha_model.latent_joint import evidence, joint

# Operation slots are status, request, change, information. Redeeming rewards
# is a second shopping request. The remaining flags
# are state change, schedule, monetary impact and account-specific context.
GROUPS = {
    "travel": [
        ("flight_status", "0100"),
        ("book_flight", "1111"),
        ("travel_notification", "1101"),
        ("carry_on", "0000"),
    ],
    "finance": [
        ("balance", "0001"),
        ("pay_bill", "1011"),
        ("credit_limit_change", "1011"),
        ("interest_rate", "0000"),
    ],
    "planning": [
        ("meeting_schedule", "0101"),
        ("schedule_meeting", "1101"),
        ("calendar_update", "1101"),
        ("next_holiday", "0100"),
    ],
    "dining": [
        ("restaurant_reviews", "0000"),
        ("restaurant_reservation", "1101"),
        ("cancel_reservation", "1101"),
        ("restaurant_suggestion", "0000"),
    ],
    "automotive": [
        ("last_maintenance", "0101"),
        ("schedule_maintenance", "1101"),
        ("insurance_change", "1011"),
        ("oil_change_how", "0000"),
    ],
    "device": [
        ("user_name", "0001"),
        ("sync_device", "1001"),
        ("change_volume", "1000"),
        ("what_can_i_ask_you", "0000"),
    ],
    "shopping": [
        ("order_status", "0001"),
        ("order", "1011"),
        ("shopping_list_update", "1001"),
        ("redeem_rewards", "1011"),
    ],
}
HELD = ("automotive", "shopping", "device")
TRAIN = tuple(k for k in GROUPS if k not in HELD)
STEPS = 160


def row(text, domain, slot, flags):
    qs = []
    for name, y in zip(
        ("operation", "writes", "scheduled", "monetary", "account"),
        [slot, *map(int, flags)],
        strict=True,
    ):
        q = dict(
            id=name,
            instructions="Classify " + name,
            label=y,
            target=[float(i == y) for i in range(4 if name == "operation" else 2)],
        )
        if name == "operation":
            q.update(
                type="choice",
                options=[dict(name=s) for s in ("status", "request", "change", "information")],
            )
        else:
            q.update(type="noul", criteria={"false": "No", "true": "Yes"})
        qs.append(q)
    return dict(workflow=domain, context={"utterance": text}, questions=qs)


def dataset():
    index = {
        k: (domain, 1 if k == "redeem_rewards" else j, f)
        for domain, group in GROUPS.items()
        for j, (k, f) in enumerate(group)
    }
    raw = {k: clinc(k) for k in ("train", "validation", "test")}
    seen = set()
    rows = {}
    for split in ("test", "validation", "train"):
        pairs = [(s, k) for s, k in raw[split] if k in index and s.casefold() not in seen]
        seen.update(s.casefold() for s, k in pairs)
        domains = TRAIN + HELD if split == "test" else TRAIN
        for domain in domains:
            group = [row(s, *index[k]) for s, k in pairs if index[k][0] == domain]
            random.Random(72).shuffle(group)
            if domain in HELD:
                rows[domain] = group
            else:
                rows.setdefault(split, []).extend(group)
    assert len(rows["train"]) == 1600
    aux = [(s, 4 if not y else 5) for s, y in training()]
    aux += [
        (s, 4 if k in ("thank_you", "greeting", "goodbye") else 5)
        for s, k in raw["train"]
        if k in ("thank_you", "greeting", "goodbye", "cancel", "no", "maybe")
    ]
    aux = [(s, y) for s, y in aux if s.casefold() not in seen]
    return rows, aux


def schedules(seed):
    # Each epoch visits the same 1,600 examples in 16 shuffled batches.
    ids = torch.arange(1600).view(4, 4, 100).transpose(0, 1)
    mixed = ids.reshape(4, 4, 4, 25).transpose(1, 2).reshape(16, 100)
    order = list(range(16))
    steps = []
    rng = random.Random(seed)
    for _ in range(STEPS // 16):
        rng.shuffle(order)
        steps.extend(order)
    return mixed, mixed[steps], ids.reshape(16, 100)[steps]


def train_head(seed, d, x, ids, y, aux, w, schedule, strength):
    torch.manual_seed(seed)
    model = IntentJoint().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, fused=True)
    label = (y[:, None] == d.options).all(-1).long().argmax(-1)
    assert torch.equal(d.options[label], y)
    schedule = schedule.cuda()
    aux_x, aux_y = aux
    samples = torch.randint(len(aux_y), (STEPS, 32), device="cuda")
    torch.cuda.synchronize()
    start = perf_counter()
    for idx, j in zip(schedule, samples, strict=True):
        p, z, c = [a[idx] for a in x]
        (delta, a), intent = model(p, z, c, ids[idx], strength)
        scores, unary = joint(d, p, delta, w + a)
        side = model.intent(model.encode(aux_x[j]))
        loss = (
            F.cross_entropy(scores, label[idx]) / 5
            + F.cross_entropy(unary.flatten(0, 1), y[idx].flatten())
            + 0.02 * delta.square().mean()
            + F.cross_entropy(intent, y[idx, 0])
            + 0.7 * F.cross_entropy(side, aux_y[j])
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return model.eval(), perf_counter() - start


def pack_text(strings):
    return torch.tensor([intent_ids(s) for s in strings], device="cuda")


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, aux = dataset()
    print(json.dumps({k: len(v) for k, v in rows.items()}), flush=True)
    ids = {k: pack_text(r["context"]["utterance"] for r in group) for k, group in rows.items()}
    y = {
        k: torch.tensor([[q["label"] for q in r["questions"]] for r in group], device="cuda")
        for k, group in rows.items()
    }
    aux = (pack_text(s for s, _ in aux), torch.tensor([a for _, a in aux], device="cuda"))
    d = JointDecoder(rows["train"], "cuda")
    bs = {k: attach(chunks(group, 8, 1), group, 8, 1) for k, group in rows.items()}
    vrows = [rows["train"][i] for i in schedules(17)[0].flatten().tolist()]
    vb = chunks(vrows, 100, 1)
    for seed in SEEDS:
        _, mixed, blocked = schedules(seed)
        v = base().cuda()
        v.load_state_dict(load(LATENT / f"v0-{seed}.pt"))
        v.set_temperature(torch.ones(3))
        v.train()
        train(v, vb.copy(), seed, STEPS, Weights(coherence=0))
        v.eval()
        m = source_model(seed)
        w = load(LATENT / f"latent-{seed}.pt")["weight"]
        with torch.no_grad():
            states = {
                k: tuple(
                    torch.cat(ts)
                    for ts in zip(*(evidence(m, inputs(b)) for b in batches), strict=True)
                )
                for k, batches in bs.items()
            }
        configs = {}
        for name, schedule, strength in (
            ("blocked", blocked, 1.0),
            ("ablation", mixed, 0.0),
            ("mixed", mixed, 1.0),
        ):
            model, seconds = train_head(
                seed, d, states["train"], ids["train"], y["train"], aux, w, schedule, strength
            )
            configs[name] = (model, strength)
            print(json.dumps(dict(seed=seed, mode=name, seconds=seconds)), flush=True)
        audit(seed, v, d, w, states, ids, y, bs, configs)


@torch.no_grad()
def audit(seed, v, d, w, states, ids, y, bs, configs):
    for k in ("validation", "test", *HELD):
        p, z, c = states[k]
        vprob = torch.cat([predict(v, inputs(b)).softmax(-1) for b in bs[k]]).reshape(-1, 5, 4)
        prob, pred = vprob.max(-1)
        arms = dict(
            v0=(pred, prob.prod(-1)),
            v0_joint=d.decode(d.scores(vprob), w),
            joint=d.decode(d.scores(p), w),
        )
        for name, (net, strength) in configs.items():
            correction, _ = net(p, z, c, ids[k], strength)
            prop = from_correction(d, p, z, c, correction, w, 1.0)
            arms[name] = (prop[0][:, 1], prop[1][:, 1])
            if name == "mixed":
                mixed_prop = prop
        prop = mixed_prop
        if k == "validation":
            router = fit_selector(prop[2][::3], prop[0][::3], y[k][::3])
        chosen, mass, use = select(prop, router)
        arms["router"] = (chosen, mass)
        novelty = unfamiliarity(ids[k], ids["train"])
        if k == "validation":
            boundary = finite_cutoff(novelty[2::3], 0.95)
            calibration = {}
            for name, (pred, mass) in arms.items():
                params = monotone_success(mass[1::3], (pred[1::3] == y[k][1::3]).all(1))
                cutoff = finite_cutoff(error_risk(mass[2::3], params), 0.8)
                calibration[name] = (params, cutoff)
            torch.save(
                dict(
                    boundary=boundary,
                    net=configs["mixed"][0].state_dict(),
                    router=router,
                    calibration=calibration,
                    weight=w,
                    options=d.options,
                    bias=d.bias,
                ),
                OUT / f"intent-{seed}.pt",
            )
            continue
        for name, (pred, mass) in arms.items():
            params, cutoff = calibration[name]
            risk = error_risk(mass, params)
            hits = pred == y[k]
            exact = hits.all(1)
            keep = risk <= cutoff
            screened = keep & (novelty <= boundary)
            print(
                json.dumps(
                    dict(
                        screened=int(screened.sum()),
                        screen_ok=int((screened & exact).sum()),
                        arm=name,
                        suite=k,
                        seed=seed,
                        exact=float(exact.float().mean()),
                        field=float(hits.float().mean()),
                        risk=float(risk.mean()),
                        brier=float(((risk - (~exact).float()) ** 2).mean()),
                        kept=int(keep.sum()),
                        correct=int((keep & exact).sum()),
                        latent=int(use.sum()),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    run()
