"""Out-of-fold branch and depth choices plus workflow recalibration."""

from dataclasses import dataclass

import numpy as np

from .dispatch import fit_gain
from .ledger import FOCUS
from .pattern_risk import PatternRisk

BASES = ("small", "large")
NEW = ("native_small", "native_large", "learned", "stopped", "skip", "cautious")
GRAPHS = tuple(f"{k}{h}" for k in BASES for h in range(4))


def fit_policy(x, utility):
    """Fit direct pairwise contrasts against the cost of each evaluated path."""
    if utility.shape != (len(x), 9):
        raise ValueError("eight native paths and a standalone head required")
    # Keep a forecast only when it earns its incremental cost on held-out examples.
    penalty = np.array(
        [0.003 + 0.0007 * h for h in range(4)] + [0.012 + 0.0007 * h for h in range(4)] + [0]
    )
    return fit_gain(x, utility, penalty, penalty=32.0)


def select(task, arm, gain):
    focus = task in FOCUS
    if arm in ("native_small", "native_large"):
        return 8 if focus else (3 if arm == "native_small" else 7)
    if arm == "skip":
        return 8 if focus else 0
    if arm not in ("learned", "stopped", "cautious"):
        raise ValueError("unknown dispatch policy")
    # A fixed-depth selector and its adaptive counterpart share the same branch.
    winner = max(([8] if focus else []) + [3, 7], key=lambda j: gain[j])
    if arm == "cautious":
        default = 8 if focus else 3
        if gain[winner] - gain[default] < 0.04:
            winner = default
    if arm == "learned" or winner == 8:
        return winner
    start = winner - 3
    return start + int(gain[start : winner + 1].argmax())


@dataclass
class WorkflowRisk(PatternRisk):
    correction: np.ndarray

    @classmethod
    def fit(cls, source, cal):
        # Fit on honest out-of-fold predictions, update joint odds on calibration.
        # Shrink each workflow's correction toward a global log odds adjustment.
        base = PatternRisk.fit(source, cal)
        p = base.distribution(*cal[:3])[:, 0].clip(1e-6, 1 - 1e-6)
        offset = np.log(p / (1 - p))
        d = cal[2]
        x = np.column_stack((np.ones(len(d)), d))
        y = cal[3].all(1)
        w = np.zeros(x.shape[1])
        reg = np.diag([3.0, *([7.0] * d.shape[1])])
        for _ in range(10):
            q = 1 / (1 + np.exp(-np.clip(offset + x @ w, -30, 30)))
            h = x.T @ ((q * (1 - q))[:, None] * x) + reg
            w += np.linalg.solve(h, x.T @ (y - q) - reg @ w)
        return cls(base.field, base.joint, w)

    def distribution(self, mass, margin, domain):
        p = super().distribution(mass, margin, domain)
        p[:, 0] *= np.exp(self.correction[0] + domain @ self.correction[1:])
        return p / p.sum(1, keepdims=True)
