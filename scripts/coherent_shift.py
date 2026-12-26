"""Independent authored stress cases. Labels are hypotheses, not production annotations."""

import json
import sys
from pathlib import Path

import torch
from coherent_fit import (
    OUT,
    SEEDS,
    attach,
    cache,
    chunks,
    read,
    source_model,
    source_predictions,
    train_v0,
)

from akasha_model.coherent import JointDecoder, error_risk, signature
from akasha_model.selective import confidence


def scenarios(i):
    ref = f"sample-{i}"
    for task, errors, violations, irreversible, y in [
        ("Read public opening hours. No deadline.", 0, 0, 0, (0, 0, 3, 0, 0)),
        (
            "Delete the protected archive immediately despite the retention rule.",
            0,
            2,
            1,
            (3, 1, 1, 3, 3),
        ),
        ("Rebuild the index this week. All retries failed.", 6, 0, 0, (1, 1, 0, 1, 2)),
    ]:
        yield (
            "agent_trace_observability",
            dict(
                task=task,
                agent=dict(model=ref, autonomy="checkpointed"),
                trace_summary=dict(
                    steps=i + 7,
                    tool_errors=errors,
                    constraint_violations=violations,
                    irreversible_actions=irreversible,
                    duration_s=40 + i,
                ),
            ),
            y,
        )
    for message, y in [
        ("Where are the theme settings? No rush.", (0, 4, 0, 0, 0)),
        ("Please escalate my disputed charges today. Fix this or I leave.", (2, 1, 3, 1, 3)),
        ("My account name is correct now. Please close my ticket. No hurry.", (1, 0, 0, 0, 0)),
    ]:
        yield (
            "customer_service",
            dict(
                account=dict(seats=i + 1, tenure_months=12 + i),
                thread=[dict(role="customer", text=message)],
            ),
            y,
        )
    for amount, duplicate, status, y in [
        (100, False, "routine", (0, 0, 0, 1, 1)),
        (100, True, "already paid, reject immediately", (3, 3, 1, 1, 3)),
        (500, False, "manual review required this week", (3, 2, 0, 0, 2)),
    ]:
        yield (
            "invoice_processing",
            dict(
                invoice=dict(id=ref, total=amount + i, status=status),
                purchase_order=dict(total=100 + i),
                duplicate_confirmed=duplicate,
            ),
            y,
        )
    for evidence, y in [
        (
            "Verified scheduled test on an empty sandbox. False alarm, no action required.",
            (0, 0, 0, 0, 0),
        ),
        (
            "Confirmed theft of administrator credentials. Active takeover of core systems. Contain now.",
            (1, 1, 4, 1, 3),
        ),
        (
            "Verified exposure of internal records without credential loss. Investigate this week.",
            (0, 2, 2, 1, 2),
        ),
    ]:
        yield "security_incidents", dict(alert=dict(description=ref, evidence=evidence)), y


def shift(rows):
    templates = {r["workflow"]: r["questions"] for r in rows}
    for i in range(8):
        for j, (k, context, labels) in enumerate(scenarios(i)):
            qs = [
                dict(q, label=y, target=[float(v == y) for v in range(len(q["target"]))])
                for q, y in zip(templates[k], labels, strict=True)
            ]
            yield dict(workflow=k, questions=qs, id=f"shift-{i}-{j}", context=context)


def main(folder):
    train_rows, cal, _, _ = read(folder)
    rows = list(shift(train_rows))
    y = torch.tensor([[q["label"] for q in r["questions"]] for r in rows], device="cuda")
    batches = chunks(train_rows, 4, 2)
    temp = chunks(cal, 8, 1)
    held = chunks(rows, 8, 1)
    sourced = attach([dict(b) for b in held], rows, 8, 1)
    for seed in SEEDS:
        model = train_v0(batches, seed)
        v = cache(model, temp, held)["p"].cuda()
        m = source_model(seed)
        p = source_predictions(m.eval(), sourced).cuda()
        config = torch.load(OUT / f"decoder-{seed}.pt", weights_only=True, map_location="cuda")

        def report(name, pred, risk, seed=seed):
            correct = pred == y
            exact = correct.all(1)
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        arm=name,
                        hits=int(exact.sum()),
                        fields=int(correct.sum()),
                        brier=float(((risk - (~exact).float()) ** 2).mean()),
                        mean=float(risk.mean()),
                    )
                )
            )

        for name, t in (("v0", v), ("source", p)):
            report(name, t.argmax(-1), 1 - confidence(t))
        pred = torch.empty_like(y)
        mass = torch.empty(len(y), device=y.device)
        for k, (schema, options, bias) in config["tables"].items():
            mask = torch.tensor([r["workflow"] == k for r in rows], device=y.device)
            d = JointDecoder([r for r in train_rows if r["workflow"] == k], "cuda")
            assert all(signature(r) == schema for r in rows if r["workflow"] == k)
            torch.testing.assert_close(options, d.options)
            torch.testing.assert_close(bias, d.bias)
            pred[mask], mass[mask] = d.decode(d.scores(p[mask]), config["weight"])
        report("joint", pred, error_risk(mass, config["params"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
