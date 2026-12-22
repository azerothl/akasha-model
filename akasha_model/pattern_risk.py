"""Joint probability of all five-field error patterns with workflow shrinkage."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .relay_policy import Partial
from .stream_risk import _logit

ERRORS = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype(float)
STATS = np.column_stack(
    [ERRORS, *(ERRORS[:, i] * ERRORS[:, j] for i, j in combinations(range(5), 2))]
)


def design(mass, margin, domain):
    n = len(mass)
    if margin.shape != (n, 5) or mass.shape != (n,) or domain.ndim != 2 or len(domain) != n:
        raise ValueError("expected tuple mass, five marginals and workflow indicators")
    gap = _logit(margin) / 4
    local = np.column_stack((np.ones(n), domain))
    interactions = (domain[:, :, None] * gap[:, None, :]).reshape(n, -1)
    return np.column_stack((np.ones(n), _logit(mass) / 4, gap, domain, interactions)), local


def estimate(features, correct, penalty, prior=0.0):
    import torch

    if correct.dtype != np.bool_ or correct.shape != (len(features), 5):
        raise ValueError("expected five boolean correctness labels per record")
    # Optimize the exact partition function even when called inside no_grad.
    with torch.enable_grad():
        x = torch.as_tensor(features, dtype=torch.float64)
        stats = torch.from_numpy(STATS)
        patterns = ((~correct) * (1 << np.arange(5))).sum(1)
        target = stats[patterns]
        reg = torch.as_tensor(penalty[:, None] * np.where(np.arange(15) < 5, 1.0, 4.0))
        offset = torch.as_tensor(prior, dtype=torch.float64)
        w = torch.zeros(x.shape[1], 15, requires_grad=True, dtype=torch.float64)
        optimizer = torch.optim.LBFGS([w], max_iter=65, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            theta = x @ w + offset
            nll = torch.logsumexp(theta @ stats.T, 1).sum() - (theta * target).sum()
            loss = nll + 0.5 * (reg * w.square()).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        return w.detach().numpy()


@dataclass
class PatternRisk:
    # Preserve the shared policy serializer's two array slots for base and offsets.
    field: np.ndarray
    joint: np.ndarray

    @classmethod
    def fit(cls, source, cal):
        x, _ = design(*source[:3])
        z, local = design(*cal[:3])
        reg = np.full(x.shape[1], 6.0)
        reg[:7] = 0.75
        weights = estimate(x, source[3], reg)
        shifts = np.full(local.shape[1], 8.0)
        shifts[0] = 2.0
        offsets = estimate(local, cal[3], shifts, z @ weights)
        return cls(weights, offsets)

    def distribution(self, *inputs):
        x, local = design(*inputs)
        score = (x @ self.field + local @ self.joint) @ STATS.T
        p = np.exp(score - score.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, *inputs):
        p = self.distribution(*inputs)
        return p @ (1 - ERRORS), p[:, 0]


class PatternFields(Partial):
    """Emit the longest confidence-ranked prefix meeting a joint probability cutoff."""

    def __init__(self, risk, cutoff=2.0):
        super().__init__(risk.field, cutoff)
        self.risk = risk

    def predict(self, *inputs):
        p = self.risk.distribution(*inputs)
        order = np.argsort(-(p @ (1 - ERRORS)), axis=1, kind="stable")
        clean = np.take_along_axis((1 - ERRORS)[None, :, :], order[:, None, :], axis=2)
        prefix = (p[:, :, None] * np.cumprod(clean, axis=2)).sum(1)
        return np.take_along_axis(prefix, order.argsort(1), axis=1).clip(0, 1)
