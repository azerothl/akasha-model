"""Cheap utility regression before selecting a single decision graph."""

import math

import numpy as np

from .ledger import FOCUS, features


def facts(row):
    """Use only the parsed context, never labels, targets, metadata or outputs."""
    c = row["context"]
    if row["workflow"] in FOCUS:
        return features(c)
    if row["workflow"] == "agent_trace_observability":
        summary = c.get("trace_summary", {})
        counts = [
            summary.get(k, 0)
            for k in (
                "steps",
                "tool_errors",
                "irreversible_actions",
                "constraint_violations",
                "duration_s",
            )
        ]
        return [
            1.0,
            *(math.log1p(max(0, v)) for v in counts),
            *(v > 0 for v in counts[1:4]),
            c.get("agent", {}).get("autonomy") == "unsupervised",
            len(c.get("constraints", ())),
        ]
    meta = c.get("context", {})
    return [
        1.0,
        meta.get("asset_criticality") == "high",
        meta.get("change_window_active", False),
        meta.get("source_on_allowlist", False),
        c.get("principal", {}).get("mfa_enrolled", False),
        *(
            math.log1p(max(0, c.get("history", {}).get(k, 0)))
            for k in (
                "credential_rotation_days_ago",
                "distinct_countries_30d",
                "logins_30d",
                "prior_alerts_90d",
            )
        ),
        len(c.get("alert", {}).get("evidence", "")) / 400,
    ]


def fit_gain(x, utilities, costs, penalty=22.0):
    """Ridge on within-case contrasts. Leave the first (constant) column free."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(utilities, dtype=np.float64) - np.asarray(costs)
    if x.ndim != 2 or not len(x) or not np.all(x[:, 0] == 1) or y.ndim != 2 or len(x) != len(y):
        raise ValueError("expected paired cases with an intercept")
    reg = np.eye(x.shape[1]) * penalty
    reg[0, 0] = 0
    return np.linalg.solve(x.T @ x + reg, x.T @ (y - y.mean(1, keepdims=True)))


def choices(task):
    return ("head", "small", "large") if task in FOCUS else ("small", "large")


def select(task, x, weights, arm):
    """Select a legal branch and depth before preparing any GPU payload."""
    if arm in ("routed", "dynamic"):
        base = choices(task)[int((x @ weights["route"]).argmax())]
    elif arm.startswith("head_") and task in FOCUS:
        base = "head"
    else:
        base = arm.removesuffix("_mix").split("_")[-1]
    if base == "head":
        return base
    h = int((x @ weights[base]).argmax()) if arm in ("dynamic", "adaptive_" + base) else 3
    return base + str(h)
