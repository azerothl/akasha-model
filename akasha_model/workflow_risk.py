"""Workflow-aware hurdle model for isolated and simultaneous mistakes."""

from dataclasses import dataclass

import numpy as np

from .relay_policy import Partial
from .stream_risk import _fit, _logit


def design(mass, marg, domain):
    n, k = marg.shape
    if k != 5 or mass.shape != (n,) or domain.ndim != 2 or len(domain) != n:
        raise ValueError("need joint probabilities, five marginals and workflow indicators")
    gap = _logit(marg)
    summary = np.column_stack((_logit(mass), gap.min(1), gap.mean(1), marg.std(1)))
    return np.column_stack(
        (
            np.ones(n),
            summary,
            domain,
            gap,
            (domain[:, :, None] * summary[:, None, :]).reshape(n, -1),
        )
    )


def adjust(x, y, offset):
    """Update only a global intercept and workflow offsets on validation."""
    w = np.zeros(x.shape[1])
    penalty = np.full(len(w), 8.0)
    penalty[0] = 2.0
    for _ in range(12):
        p = 1 / (1 + np.exp(-np.clip(offset + x @ w, -30, 30)))
        h = x.T @ ((p * (1 - p))[:, None] * x) + np.diag(penalty)
        change = np.linalg.solve(h, x.T @ (p - y) + penalty * w)
        w -= change
        if np.max(abs(change)) < 1e-7:
            break
    return w


def targets(correct):
    errors = (~correct).sum(1)
    multi = errors >= 2
    single = errors == 1
    yield np.ones(len(errors), bool), multi
    yield ~multi, single
    for use in (single, multi):
        for j in range(5):
            yield use, ~correct[:, j]


@dataclass
class WorkflowRisk:
    # Rows 0 and 1 predict multiple errors and a single error given fewer than two.
    # The other ten predict the affected fields conditional on each error type.
    field: np.ndarray
    joint: np.ndarray

    @classmethod
    def fit(cls, source, cal):
        x = design(*source[:3])
        z = design(*cal[:3])
        group = np.column_stack((np.ones(len(z)), cal[2]))
        weights, local = [], []
        for (train, y), (val, labels) in zip(targets(source[3]), targets(cal[3]), strict=True):
            w = _fit(x[train], y[train])
            weights.append(w)
            local.append(adjust(group[val], labels[val], z[val] @ w))
        return cls(np.stack(weights), np.stack(local))

    def probabilities(self, mass, margin, domain):
        x = design(mass, margin, domain)
        group = np.column_stack((np.ones(len(x)), domain))
        logits = x @ self.field.T + group @ self.joint.T
        p = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
        multiple = p[:, 0]
        isolated = (1 - multiple) * p[:, 1]
        clean = (1 - multiple) * (1 - p[:, 1])
        which = p[:, 2:7] / p[:, 2:7].sum(1, keepdims=True)
        wrong = isolated[:, None] * which + multiple[:, None] * p[:, 7:]
        return 1 - wrong, np.column_stack((clean, isolated, multiple))

    def predict(self, *inputs):
        fields, types = self.probabilities(*inputs)
        return fields, types[:, 0]


class WorkflowFields(Partial):
    def __init__(self, risk, cutoff=2.0):
        super().__init__(risk.field, cutoff)
        self.risk = risk

    def predict(self, *inputs):
        return self.risk.predict(*inputs)[0]
