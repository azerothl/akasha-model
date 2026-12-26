"""Lightweight host-side prediction of E5 log-loss gain."""

import math
from dataclasses import dataclass

import numpy as np


def descriptors(texts, task, tasks, temporal):
    lengths = [math.log1p(len(t.encode())) for t in texts]
    a, _, b = [set(s.casefold().split()) for s in texts]
    full = " ".join(texts)
    n = max(1, len(full))
    return [
        *[float(task == t) for t in tasks],
        float(temporal),
        *lengths,
        len(a & b) / max(1, len(a | b)),
        sum(c.isdigit() for c in full) / n,
        sum(ord(c) > 127 for c in full) / n,
    ]


@dataclass
class Gate:
    weight: np.ndarray
    intercept: float
    cutoff: float

    @classmethod
    def fit(cls, x, gain, budget=0.20):
        """Learn clipped gain on validation only. Budget applies to validation traffic."""
        x = np.asarray(x, dtype=float)
        gain = np.clip(np.asarray(gain, dtype=float), -1.0, 1.0)
        if x.ndim != 2 or len(x) == 0 or gain.shape != (len(x),) or not 0 <= budget < 1:
            raise ValueError("invalid calibration batch or routing budget")
        mu = x.mean(0)
        scale = x.std(0).clip(min=0.01)
        z = (x - mu) / scale
        w = np.linalg.solve(z.T @ z + 30 * np.eye(x.shape[1]), z.T @ (gain - gain.mean())) / scale
        intercept = float(gain.mean() - mu @ w)
        scores = x @ w + intercept
        cutoff = max(0.02, float(np.sort(scores)[len(scores) - 1 - int(len(scores) * budget)]))
        return cls(w, intercept, cutoff)

    def use_e5(self, x):
        return bool(self.weight @ x + self.intercept > self.cutoff + 1e-10)
