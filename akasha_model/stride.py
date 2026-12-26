"""Joint readouts for five related decisions and early selection of a frozen relay."""

import math
import re
from itertools import combinations

import numpy as np

from .blend import TRACE, observations
from .ledger import FOCUS, INVOICE, SUPPORT, features
from .pattern_risk import PatternRisk

WIDTH = 96
MODES = ("linked", "targeted", "mixture", "early")
CUES = tuple(
    re.compile(s)
    for s in (
        r"fraud|stolen|unauthori|dispute|chargeback",
        r"cancel|leave|switch|competitor|terminat|closing|provider|losing",
        r"still|multiple|second|already|again|weeks|third|repeated",
        r"escalat|supervisor|manager|human|specialist|representative",
        r"urgent|right away|today|asap|immediate|as soon|now\b",
        r"broken|error|crash|glitch|freeze|bug|fail|stopped|connect",
        r"deliver|courier|parcel|tracking|package|shipping|arriv",
        r"refund|return|money back|reimburs|reverse",
        r"charge|payment|credit|bill|debit|invoice",
        r"password|log.?in|account|reset|access|verification",
        r"ticket|receipt|proof|attach|reference|order number",
        r"thanks|thank you|appreciate|resolved|works now|fixed",
    )
)


def inputs(task, c, base=None):
    """Expand pre-resolved business facts without IDs, annotations or response metadata."""
    x = list(base if base is not None else (features(c) if task in FOCUS else observations(c)))
    if task == SUPPORT:
        msgs = [
            m["text"].casefold() for m in c.get("thread", ()) if m.get("role") == "customer"
        ] or [""]
        for s in (msgs[0], " ".join(msgs[1:])):
            x.extend(bool(p.search(s)) for p in CUES)
        x.extend((len(msgs) / 6, "?" in msgs[0], "!" in msgs[-1]))
        x.extend(x[i] * x[j] for i, j in ((9, 11), (10, 11), (9, 12), (4, 12), (1, 9)))
    elif task == INVOICE:
        a, b = c["invoice"], c.get("purchase_order") or {}
        amount = float(a.get("total_usd", 0))
        order = float(b.get("total_usd", 0))
        difference = abs(amount - order)
        received = (c.get("delivery") or {}).get("received_qty")
        qty = sum(v.get("qty", 0) for v in b.get("lines", ()))
        pay = c.get("payment") or {}
        due = pay.get("days_until_due")
        expiry = pay.get("discount_expires_in_days")
        x.extend(difference >= t for t in (0.01, 0.1, 2, 10, 50, 100, 1000))
        x.extend(difference / max(1, abs(order)) > v for v in (0.0001, 0.005, 0.02, 0.1, 0.25))
        x.extend(
            [
                math.log1p(difference) / 10,
                received is not None and received < qty,
                received is not None and received > qty,
                received is not None and received == 0,
                (pay.get("status") == "overdue" and difference >= 1),
                expiry is not None and expiry < 0,
                expiry is not None and expiry == 0,
            ]
        )
        x.extend(due is not None and due <= t for t in (-14, -2, 2, 5, 10, 21))
        x.extend(x[15] * x[i] for i in (1, 7, 13, 18, 21))
    elif task == TRACE:
        a = c["trace_summary"]
        errors = a.get("tool_errors", 0)
        duration = a.get("duration_s", 0)
        steps = a.get("steps", 0)
        x.extend(duration > t for t in (30, 60, 120, 240, 360, 600))
        x.extend(steps >= t for t in (5, 8, 11))
        for flag in (x[1], x[2], x[1] and x[2]):
            x.extend(flag and errors == j for j in range(4))
        x.extend(x[1] * x[i] for i in (6, 7, 8))
        x.extend(x[2] * x[i] for i in (6, 7, 8))
    else:
        meta = c.get("context", {})
        priv = "secrets:read" in c.get("principal", {}).get("privileges", ())
        rule = c["alert"].get("rule")
        auth = rule in (
            "dormant_account_use",
            "new_country_login",
            "brute_force",
            "token_reuse",
            "impossible_travel",
        )
        risky = meta.get("asset_criticality") in ("high", "crown_jewel")
        for flag in [
            auth,
            priv,
            risky,
            not meta.get("source_on_allowlist"),
            not meta.get("change_window_active"),
        ]:
            x.extend(
                flag and val
                for val in (
                    auth,
                    priv,
                    risky,
                    not meta.get("source_on_allowlist"),
                    not meta.get("change_window_active"),
                    not c.get("principal", {}).get("mfa_enrolled"),
                )
            )
    if len(x) > WIDTH:
        raise ValueError("unexpected evidence width")
    return x + [0.0] * (WIDTH - len(x))


def joint_fit(x, options, y, soft):
    """Fit five unary scores and ten pair potentials. Fold into one affine serving matrix."""
    import torch
    from torch.nn import functional as F

    x = x.double()
    fields = F.one_hot(options.long(), 5).flatten(1).double()
    pairs = torch.stack(
        [5 * options[:, a] + options[:, b] for a, b in combinations(range(5), 2)], 1
    )
    links = F.one_hot(pairs.long(), 25).flatten(1).double()
    match = (options[None] == y[:, None]).all(2)
    if not match.sum(1).eq(1).all():
        raise ValueError("training tuple missing or ambiguous")
    idx = match.long().argmax(1)
    target = 0.6 * fields[idx] + 0.4 * soft.double().flatten(1)
    with torch.enable_grad():
        w = x.new_zeros(x.size(1), 25, requires_grad=True)
        theta = x.new_zeros(links.size(1), requires_grad=True)
        opt = torch.optim.LBFGS([w, theta], max_iter=65, line_search_fn="strong_wolfe")

        def step():
            opt.zero_grad()
            logits = (x @ w) @ fields.T + links @ theta
            marg = logits.softmax(1) @ fields
            nll = (
                F.cross_entropy(logits, idx, reduction="sum")
                - 0.42 * (target * marg.clamp_min(1e-12).log()).sum()
            )
            loss = (
                nll
                + 0.98 * w[1:].square().sum()
                + 0.1 * w[0].square().sum()
                + 1.8 * theta.square().sum()
            )
            loss.backward()
            return loss

        opt.step(step)
    result = w.detach() @ fields.T
    result[0] += links @ theta.detach()
    return result.float()


def scale(scores, expert, options, y):
    """Choose one residual strength from out-of-fold predictions on training cases."""
    grid = scores.new_tensor([0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75])
    logits = scores[None] + grid[:, None, None] * expert[None]
    exact = (options[None] == y[:, None]).all(2)
    loss = -(logits.log_softmax(2) * exact[None]).sum(2).mean(1)
    return float(grid[(loss + 0.015 * grid).argmin()])


def choose(x, gain):
    return MODES[int(np.argmax(np.asarray(x) @ gain))]


class MassRisk(PatternRisk):
    """Average two estimates of exact agreement, preserving relative error probabilities."""

    def distribution(self, mass, margin, domain):
        p = super().distribution(mass, margin, domain)
        exact = 0.5 * (p[:, 0] + np.clip(mass, 0, 1))
        failure = p[:, 1:].sum(1, keepdims=True)
        p[:, 1:] = np.divide(
            p[:, 1:], failure, out=np.full_like(p[:, 1:], 1 / 31), where=failure > 0
        ) * (1 - exact[:, None])
        p[:, 0] = exact
        return p


# Match the order of the twelve English support cues to the paired GROUPS encoder.
PAIRED_CUES = (14, 8, 10, 11, 5, 4, 2, 3, 1, 0, 17, 15)


def localized(c, base, language):
    """Reuse paired probabilities in place of English-only lexical indicators."""
    x = inputs(SUPPORT, c, base)
    msgs = [m["text"] for m in c.get("thread", ()) if m.get("role") == "customer"] or [""]
    for j, s in enumerate((msgs[0], " ".join(msgs[1:]))):
        if s:
            scores, topic = language.predict(s)
            scores[:5] = (1 - language.topic_weight) * scores[:5] + language.topic_weight * topic
            values = [float(scores[k]) for k in PAIRED_CUES]
        else:
            values = [0.0] * len(PAIRED_CUES)
        start = 64 + j * len(PAIRED_CUES)
        x[start : start + len(values)] = values
    return x
