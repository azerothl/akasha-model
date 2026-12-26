"""Observable invoice and conversation features for an optional field readout."""

import math
import re

import numpy as np

SUPPORT = "customer_service"
INVOICE = "invoice_processing"
FOCUS = (SUPPORT, INVOICE)
WIDTH = 64

# Keep topic, affect and requested response separate. No workflow labels are inputs.
GROUPS = tuple(
    re.compile(s)
    for s in (
        r"password|log.?in|account|sign.?in|profil|access|subscription|membership",
        r"bill|charg|invoic|payment|credit card|fee|debited|statement",
        r"deliver|ship|courier|parcel|track|arrival|package|dispatch|arriv",
        r"refund|return|money back|reimburs|revers|repay|chargeback",
        r"crash|glitch|error|bug|connect|load|broken|not work|technical|freeze|fail|stuck",
        r"urgent|immediat|right now|asap|today|tonight|critical|cannot wait|right away",
        r"this week|tomorrow|soon|deadline|before|business day|within|priority",
        r"no hurry|whenever|no rush|no urgency|can wait|not urgent",
        r"cancel|leav|competitor|terminat|switch|elsewhere|close my account|legal|lawsuit|dispute",
        r"frustrat|annoy|angry|unacceptable|upset|disappoint|terrible|ridiculous|outrage|fed up",
        r"again|third|twice|still |repeated|second|another|already|keep |multiple",
        r"human|manager|supervisor|escalat|representative|someone|specialist",
        r"resolved|fixed|all set|close the ticket|close this|sorted|solved|working now|never mind",
        r"how (do|can)|where|explain|wondering|what is|information|question|possible",
        r"duplicate|double|twice|unauthori|fraud|wrong|overcharg",
        r"thanks|thank you|appreciate|please|kindly",
        r"unable|can't|can.t|cannot|locked|blocked|down|lost|missing|never",
        r"order|receipt|number|reference|attached|evidence|proof",
    )
)


def features(context):
    """Fixed width, independent of question ordering, gold, ID and generation metadata."""
    x = [1.0]
    if "thread" in context:
        thread = context["thread"]
        texts = [m["text"].casefold() for m in thread if m.get("role") != "agent"] or [""]
        for s in (" ".join(texts), texts[-1]):
            x.extend(bool(pattern.search(s)) for pattern in GROUPS)
            x.extend((min(s.count("!"), 3) / 3, "?" in s, min(len(s) / 400, 1)))
        a = context.get("account", {})
        orders = context.get("orders", [])
        x.extend(
            (
                len(thread) / 7,
                len(orders) / 4,
                a.get("tier") == "enterprise",
                a.get("tier") == "premium",
                a.get("tenure_months", 0) / 60,
                a.get("prior_tickets_90d", 0) / 5,
                math.log1p(max(a.get("seats", 0), 0)) / 6,
                math.log1p(max(a.get("lifetime_value_usd", 0), 0)) / 10,
                any(o.get("status") == "refunded" for o in orders),
            )
        )
    elif "invoice" in context:
        bill, order = context["invoice"], context.get("purchase_order", {})
        received = context.get("delivery") or {}
        pay = context.get("payment") or {}
        vendor = context.get("vendor_history") or {}

        def amount(doc):
            return float(doc.get("total_usd", doc.get("total", 0)))

        def units(doc):
            return sum(q.get("qty", 0) for q in doc.get("lines", []))

        a, b = amount(bill), amount(order)
        diff = abs(a - b)
        rel = diff / max(1.0, abs(b))
        due = pay.get("days_until_due")
        qty, po = units(bill), units(order)
        actual = received.get("received_qty")
        x.extend(
            (
                diff < 0.005,
                a > b + 0.005,
                b > a + 0.005,
                diff >= 0.005 and diff < 1,
                rel > 0.001,
                rel > 0.01,
                rel > 0.05,
                rel > 0.2,
                min(rel, 1),
                math.log1p(abs(a)) / 14,
                qty > po,
                qty < po,
                actual is not None and actual != qty,
                actual is not None and actual != po,
                bill.get("id") in vendor.get("prior_invoice_ids", []),
                len(bill.get("lines", [])) > len(order.get("lines", [])),
                "exception" in received.get("condition", "").casefold(),
                vendor.get("disputes_12m", 0) / 10,
                vendor.get("invoices_12m", 0) / 100,
                pay.get("status") == "overdue",
                due is None,
                (pay.get("early_payment_discount_pct") or 0) > 0,
            )
        )
        x.extend(due is not None and due <= t for t in (-7, -1, 0, 1, 3, 7, 14, 30))
        discount = pay.get("discount_expires_in_days")
        x.extend(discount is not None and 0 <= discount <= t for t in (1, 3, 7))
        x.extend(
            (
                float(diff < 0.005 and qty == po and actual == qty),
                any(
                    "freight" in str(line.get("sku", "")).casefold()
                    for line in bill.get("lines", [])
                ),
            )
        )
    if len(x) > WIDTH:
        raise ValueError("business feature overflow")
    return x + [0.0] * (WIDTH - len(x))


def learn(rows, options, extra=(), *, design=features):
    """Regularized field likelihood with a small auxiliary weight for simulated histories."""
    import torch

    data = [*rows, *extra]
    x = torch.tensor([design(r["context"]) for r in data], dtype=torch.float64)
    weights = torch.ones(len(data), dtype=torch.float64)
    weights[len(rows) :] = 0.15
    with torch.enable_grad():
        counts = [len(q["target"]) for q in rows[0]["questions"]]
        y = torch.tensor([[q["label"] for q in r["questions"]] for r in data])
        target = torch.zeros(len(data), 5, 5, dtype=x.dtype)
        for i, k in enumerate(counts):
            soft = torch.tensor([r["questions"][i]["target"] for r in data], dtype=x.dtype)
            target[:, i, :k] = 0.4 * soft + 0.6 * torch.nn.functional.one_hot(y[:, i], k)
        mask = torch.arange(5)[None] >= torch.tensor(counts)[:, None]
        w = torch.zeros(WIDTH, 25, dtype=x.dtype, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=70, line_search_fn="strong_wolfe")

        def step():
            opt.zero_grad()
            logits = (x @ w).reshape(-1, 5, 5).masked_fill(mask, -1e5)
            nll = -(target * logits.log_softmax(2)).sum((1, 2))
            loss = weights @ nll + 0.65 * w[1:].square().sum() + 0.1 * w[0].square().sum()
            loss.backward()
            return loss

        opt.step(step)
    # Fuse the five linear heads into one score per candidate tuple.
    choices = torch.as_tensor(np.asarray(options), dtype=torch.long)
    return w.detach().reshape(WIDTH, 5, 5)[:, torch.arange(5), choices].sum(-1).float()
