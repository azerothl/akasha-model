"""Estimate rare field failures separately in the overconfident tail."""

from dataclasses import dataclass

import numpy as np

from .relay_policy import predictors
from .stream_risk import _fit, _predict


@dataclass
class TailError:
    common: np.ndarray
    tail: np.ndarray

    @classmethod
    def fit(cls, mass, margin, domain, correct):
        x = predictors(mass, margin, domain)
        wrong = ~correct.reshape(-1)
        high = margin.reshape(-1) >= 0.90
        common = _fit(x, wrong)
        # Stabilize the separate tail estimator by fitting a residual on top
        # of the common log odds, shrinking rare groups towards the pooled fit.
        residual = np.zeros_like(common)
        if high.any():
            z = x[high]
            for _ in range(20):
                p = _predict(z, common + residual)
                h = z.T @ ((p * (1 - p))[:, None] * z) + 10 * np.eye(len(residual))
                step = np.linalg.solve(h, z.T @ (p - wrong[high]) + 10 * residual)
                residual -= step
                if np.max(np.abs(step)) < 1e-7:
                    break
        return cls(common, common + residual)

    def predict(self, mass, margin, domain):
        x = predictors(mass, margin, domain)
        common = _predict(x, self.common)
        tail = _predict(x, self.tail)
        return 1 - np.where(margin.ravel() >= 0.90, tail, common).reshape(margin.shape)


def top_field(p):
    """Emit at most one field, breaking exact ties by schema position."""
    return np.where(np.arange(p.shape[1]) == p.argmax(1)[:, None], p, 0)
