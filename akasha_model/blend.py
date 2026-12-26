"""Context-only features and cross-fitted logit pooling for the two relay workflows."""

import math
import re

from .ledger import WIDTH

TRACE = "agent_trace_observability"
SECURITY = "security_incidents"
ARMS = ("specialized", "evidence", "unfed", "fixed", "adaptive")
RULES = (
    "dormant_account_use",
    "new_country_login",
    "mass_download",
    "privilege_escalation",
    "disabled_logging",
    "data_egress",
    "brute_force",
    "token_reuse",
    "config_drift",
    "malware_signature",
    "suspicious_process",
    "impossible_travel",
)


def observations(c):
    """Keep unknown categories out of known indicator columns. Ignore IDs and names."""
    x = [1.0]
    if "trace_summary" in c:
        summary = c["trace_summary"]
        mode = c.get("agent", {}).get("autonomy")
        text = c.get("task", "").casefold()
        bad, write = (
            summary.get(k, 0) > 0 for k in ("constraint_violations", "irreversible_actions")
        )
        errors = summary.get("tool_errors", 0)
        levels = [errors >= i for i in range(1, 4)]
        modes = [mode == v for v in ("unsupervised", "checkpointed", "dry_run")]
        x.extend([bad, write, *levels, *modes, bad and write])
        for a in [bad, write, *modes]:
            x.extend(a and b for b in levels)
        for a in modes:
            x.extend([a and bad, a and write])
        steps = max(1, summary.get("steps", 1))
        x.extend(
            [
                steps / 12,
                errors / steps,
                math.log1p(max(0, summary.get("duration_s", 0)) / steps),
                len(c.get("constraints", ())) / 4,
            ]
        )
        x.extend(
            bool(re.search(p, text))
            for p in (
                "delete|eras|revoke",
                "deploy|production|release",
                "account|personal|private",
                "mail|message|notify",
                "payment|refund|bill",
                "read|list|summari|report",
                "password|secret|access",
                "update|change|edit",
            )
        )
    elif "alert" in c:
        a, ctx, user, hist = (c.get(k, {}) for k in ("alert", "context", "principal", "history"))
        rule = a.get("rule")
        crit = ctx.get("asset_criticality")
        allowed, change, mfa, priv = (
            bool(v)
            for v in (
                ctx.get("source_on_allowlist"),
                ctx.get("change_window_active"),
                user.get("mfa_enrolled"),
                "secrets:read" in user.get("privileges", ()),
            )
        )
        x.extend(rule == v for v in RULES)
        x.extend(crit == v for v in ("low", "medium", "high", "crown_jewel"))
        x.extend(
            user.get("type") == v
            for v in (
                "admin",
                "service_account",
                "ci_runner",
                "shared_mailbox",
                "employee",
                "contractor",
            )
        )
        x.extend([allowed, change, mfa, priv, allowed and change, priv and not mfa])
        for flag in (allowed, change, priv, mfa):
            x.extend(flag and crit == v for v in ("high", "crown_jewel"))
        for k, levels in (
            ("prior_alerts_90d", (1, 3, 8)),
            ("credential_rotation_days_ago", (90, 180, 365)),
            ("distinct_countries_30d", (2, 4)),
            ("logins_30d", (10, 100)),
        ):
            x.extend(hist.get(k, 0) >= v for v in levels)
        text = a.get("evidence", "").casefold()
        x.extend(
            bool(re.search(p, text))
            for p in (
                r"\b(?:approved|schedul|expected|authorized)",
                r"\b(?:usual|known|familiar)\b",
                "backup|migration|maintenance",
                "anonym|proxy|vpn",
                "fail|denied|blocked",
                "success",
                "malicious|malware|suspicious",
                "exfiltrat|external|public",
                "no mfa|without mfa|bypass",
                "unusual|unknown|unfamiliar",
            )
        )
    else:
        raise ValueError("expected trace or incident context")
    if len(x) > WIDTH:
        raise ValueError("feature overflow")
    return x + [0.0] * (WIDTH - len(x))


def pool(name, x, head, compact, zero, three, w):
    """Hold mixture weights fixed across the depth ablation."""
    if name == "unfed":
        large = zero
    elif name == "fixed":
        large = three
    elif name == "adaptive":
        gate = (x @ w[3:, None]).sigmoid()
        large = zero + gate * (three - zero)
    else:
        raise ValueError(name)
    return w[0] * head + w[1] * compact + w[2] * large


def fit(x, head, compact, zero, three, options, y):
    """Fit nonnegative scales, then learn a soft depth gate from decision error."""
    import torch

    match = options[None] == y[:, None]
    exact = match.all(2)
    if not exact.any(1).all():
        raise ValueError("target missing from training options")
    label = exact.long().argmax(1)

    def loss(scores):
        marginal = (scores.softmax(1).unsqueeze(-1) * match).sum(1)
        return (
            torch.nn.functional.cross_entropy(scores, label)
            - 0.6 * marginal.clamp_min(1e-8).log().mean()
        )

    with torch.enable_grad():
        scale = x.new_zeros(3, requires_grad=True)
        gate = x.new_zeros(x.size(1), requires_grad=True)
        for param, name in ((scale, "fixed"), (gate, "adaptive")):
            opt = torch.optim.LBFGS([param], max_iter=35, line_search_fn="strong_wolfe")

            def closure(param=param, name=name, opt=opt):
                opt.zero_grad()
                w = torch.cat((scale.exp() if name == "fixed" else scale.detach().exp(), gate))
                penalty = 0.005 if name == "fixed" else 0.0002
                err = (
                    loss(pool(name, x, head, compact, zero, three, w))
                    + penalty * param.square().sum()
                )
                err.backward()
                return err

            opt.step(closure)
    return torch.cat((scale.detach().exp(), gate.detach()))
