"""Validation-fitted gain, per-field error estimates and selective output."""

from dataclasses import dataclass

import numpy as np

from .risk_bound import upper
from .stream_risk import TailGate, _fit, _logit, _predict, field_features

FIELD_GRID = (0.8, 0.9, 0.95, 0.99)


def gain_features(raw, domain):
    marg = raw[:, 6:11]
    return np.column_stack((np.ones(len(raw)), domain, raw[:, 5], marg, marg.min(1), marg.mean(1)))


@dataclass
class Gain:
    weights: np.ndarray
    threshold: float
    capped: bool

    @classmethod
    def fit(cls, fast, slow, domain, y, capped):
        # Charge a fixed cost for the additional pass. Estimate utility only on validation.
        def utility(out):
            ok = out[:, :5] == y
            return 0.5 * (ok.all(1) + ok.mean(1))

        x = gain_features(fast, domain)
        ridge = np.eye(x.shape[1]) * 2
        ridge[0, 0] = 0.1
        weights = np.linalg.solve(x.T @ x + ridge, x.T @ (utility(slow) - utility(fast)))
        cutoff = 0.02
        if capped:
            n = int(len(fast) * 0.04)
            if not n:
                raise ValueError("the cap needs at least 25 validation cases")
            cutoff = max(cutoff, float(np.sort(x @ weights)[-n]))
        return cls(weights, cutoff, capped)

    def start(self):
        return TailGate(self.threshold) if self.capped else None

    def choose(self, raw, domain, tail):
        gain = float((gain_features(raw, domain) @ self.weights)[0])
        return tail.choose(gain) if self.capped else gain >= self.threshold


def predictors(mass, marg, domain):
    n, k = marg.shape
    joint = mass[:, 0] if mass.ndim == 2 else mass
    fields = np.tile(np.eye(k), (n, 1))
    confidence = _logit(marg).reshape(-1, 1)
    others = (marg.sum(1, keepdims=True) - marg) / (k - 1)
    return np.column_stack(
        (
            field_features(marg, domain),
            fields * confidence,
            _logit(others).reshape(-1),
            np.repeat(_logit(joint), k),
            np.repeat(marg.std(1), k),
        )
    )


def partial_certificate(p, correct, grid=FIELD_GRID):
    """Count a dossier once and fail it if any returned field is wrong."""
    if p.shape != correct.shape or p.ndim != 2 or p.shape[1] != 5:
        raise ValueError("expected matched five-field records")
    if correct.dtype != np.bool_:
        raise ValueError("correctness must be boolean")
    if not len(grid) or any(not 0 <= t <= 1 for t in grid):
        raise ValueError("expected a nonempty probability grid")
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("invalid field probability")
    rows = []
    for threshold in grid:
        selected = p >= threshold
        n = int(selected.any(1).sum())
        wrong = int((selected & ~correct).any(1).sum())
        rows.append((threshold, n, wrong, upper(wrong, n, 0.05 / len(grid))))
    valid = [item for item in rows if item[3] <= 0.05]
    return max(valid, key=lambda item: item[1])[0] if valid else 2.0, rows


@dataclass
class Partial:
    weights: np.ndarray
    cutoff: float = 2.0

    @classmethod
    def fit(cls, mass, marg, domain, correct):
        return cls(_fit(predictors(mass, marg, domain), correct.flatten()))

    def predict(self, mass, marg, domain):
        return _predict(predictors(mass, marg, domain), self.weights).reshape(marg.shape)

    def emit(self, choices, p):
        return np.where(p >= self.cutoff, choices, -1)
