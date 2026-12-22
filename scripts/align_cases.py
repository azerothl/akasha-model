"""Procedural histories for a separate, rule-labeled transfer and risk audit."""

import random
from copy import deepcopy

from akasha_model.ledger import INVOICE, SUPPORT

# No sentences shared between training, calibration, risk and evaluation.
PROMPTS = (
    (
        "I need my account password reset",
        "There is a second charge on my bill",
        "The parcel has not arrived",
        "I would like a refund",
        "The desktop app keeps crashing",
    ),
    (
        "My profile is locked at sign in",
        "My invoice lists an incorrect fee",
        "The tracking page shows no delivery",
        "Please reimburse my purchase",
        "The portal fails to load",
    ),
    (
        "Can you restore access to my subscription",
        "My payment was debited twice",
        "Could you check the shipment",
        "I want my money back",
        "I see an error after startup",
    ),
    (
        "I cannot log in to my membership",
        "Why is the statement showing a duplicate charge",
        "The courier missed the scheduled arrival",
        "Could you reverse this transaction",
        "The mobile client freezes on launch",
    ),
)
MOOD = (
    ("Thank you", "This is annoying", "This is unacceptable again", "I will cancel"),
    (
        "Appreciate your help",
        "A little disappointed",
        "Very frustrated after repeated attempts",
        "I am switching providers",
    ),
    (
        "I am happy to provide details",
        "Slightly upset",
        "A terrible experience for the third time",
        "I will leave your service",
    ),
    (
        "Thanks for looking into it",
        "I find this frustrating",
        "I am fed up with this happening again",
        "I am taking my business elsewhere",
    ),
)
DUE = (
    ("No rush", "Normal priority", "This week", "Today please"),
    ("It can wait", "When convenient", "Within five business days", "Immediate response needed"),
    ("No hurry", "Use the usual queue", "Before this week ends", "This is urgent"),
    ("There is no urgency", "Standard turnaround is fine", "By tomorrow", "I need help right away"),
)
SPLITS = ("train", "cal", "risk", "test")


def history(rng, group, task):
    if task == SUPPORT:
        topic = rng.randrange(5)
        mood = rng.randrange(4)
        deadline = rng.randrange(4)
        human = mood >= 2 or rng.random() < 0.18
        value = rng.randint(2, 450)
        first = PROMPTS[group][topic] + ". " + MOOD[group][mood] + "."
        detail = f"Reference {rng.randrange(100000, 999999)}. " + DUE[group][deadline] + "."
        if human:
            detail += (
                " "
                + (
                    "Get a manager.",
                    "Escalate this case.",
                    "Can a supervisor handle it?",
                    "I need a human representative.",
                )[group]
            )
        thread = [
            dict(role="customer", text=first),
            dict(
                role="agent",
                text=(
                    "Please share details.",
                    "What is the reference?",
                    "Can you clarify your request?",
                    "How soon do you need a reply?",
                )[group],
            ),
            dict(role="customer", text=detail),
        ]
        account = dict(
            tier=rng.choice(("premium", "enterprise", "basic")),
            tenure_months=rng.randint(1, 60),
            prior_tickets_90d=rng.randrange(7),
            seats=rng.randrange(1, 20),
        )
        action = (
            2 if human else 3 if topic == 3 and value <= 100 else 4 if topic in (1, 2, 3) else 0
        )
        return dict(
            account=account, thread=thread, orders=[dict(amount_usd=value, status="settled")]
        ), (action, topic, mood, int(human), deadline)
    if task != INVOICE:
        raise ValueError(task)
    ref = f"INV-{rng.randrange(10**8, 10**9)}"
    duplicate = rng.random() < 0.18
    qty = rng.randint(5, 200)
    received = qty - int(rng.random() < 0.16)
    unit = rng.randint(100, 30000) / 100
    requested = round(qty * unit, 2)
    extra = rng.choice(
        (0.0, 0.0, 0.0, 0.01, 0.12, round(requested * 0.03, 2), round(requested * 0.28, 2))
    )
    total = round(requested + extra, 2)
    days = rng.randint(-6, 30)
    severity = (
        3 if received != qty or extra > 0.1 * requested else 2 if extra >= 1 else int(extra != 0)
    )
    disposition = 3 if duplicate else (0, 0, 2, 1)[severity]
    urgency = 3 if days <= 0 else 2 if days <= 7 else 1 if days <= 21 else 0
    return dict(
        invoice=dict(
            id=ref,
            vendor=("Components", "Laboratory", "Logistics", "Supply")[group],
            total_usd=total,
            lines=[dict(qty=qty, unit_usd=round(total / qty, 4))],
        ),
        purchase_order=dict(total_usd=requested, lines=[dict(qty=qty, unit_usd=unit)]),
        vendor_history=dict(
            prior_invoice_ids=[ref if duplicate else f"INV-{rng.randint(1000, 9000)}"],
            disputes_12m=rng.randrange(6),
        ),
        delivery=dict(
            received_qty=received,
            condition="accepted" if received == qty else "accepted with exceptions",
        ),
        payment=dict(days_until_due=days, status="overdue" if days < 0 else "open"),
    ), (severity, disposition, int(duplicate), int(severity == 0), urgency)


def generate(train, split, n):
    templates = {r["workflow"]: r["questions"] for r in train}
    group = SPLITS.index(split)
    rng = random.Random(4379 + group)
    for i in range(n):
        task = (SUPPORT, INVOICE)[i % 2]
        context, y = history(rng, group, task)
        questions = deepcopy(templates[task])
        for q, j in zip(questions, y, strict=True):
            q["label"] = j
            q["target"] = [float(k == j) for k in range(len(q["target"]))]
            assert sum(q["target"]) == 1
        yield dict(id=f"scenario-{split}-{i}", workflow=task, context=context, questions=questions)
