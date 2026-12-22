"""Partial pooling by field and workflow, with an independent tuple calibrator."""

from dataclasses import dataclass

import numpy as np


def _logit(x):
    p = np.clip(x, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def _predict(x, w):
    return 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))


def _fit(x, y):
    # Penalize group effects more strongly than the common intercept.
    penalty = np.full(x.shape[1], 5.0)
    penalty[0] = 0.5
    w = np.zeros(x.shape[1])
    for _ in range(20):
        p = _predict(x, w)
        h = x.T @ ((p * (1 - p))[:, None] * x) + np.diag(penalty)
        update = np.linalg.solve(h, x.T @ (p - y) + penalty * w)
        w -= update
        if np.max(np.abs(update)) < 1e-7:
            break
    return w


def field_features(marginal, domain):
    n, k = marginal.shape
    d = np.repeat(domain, k, axis=0)
    f = np.tile(np.eye(k), (n, 1))
    return np.column_stack(
        (
            np.ones(n * k),
            _logit(marginal).reshape(-1),
            d,
            f,
            (d[:, :, None] * f[:, None, :]).reshape(n * k, -1),
        )
    )


def joint_features(mass, p, domain):
    return np.column_stack(
        (np.ones(len(p)), _logit(mass), _logit(p.min(1)), _logit(p.prod(1)), domain)
    )


@dataclass
class Hierarchy:
    field: np.ndarray
    joint: np.ndarray

    @classmethod
    def fit(cls, mass, marginal, domain, correct):
        n, k = marginal.shape
        if n < 5 or k != 5 or correct.shape != marginal.shape:
            raise ValueError("need five fields and at least five dossiers")
        x = field_features(marginal, domain)
        # Entire dossiers stay together in each fold.
        folds = np.random.default_rng(39).permutation(n) % 5
        oof = np.empty(n * k)
        for i in range(5):
            test = np.repeat(folds == i, k)
            w = _fit(x[~test], correct.reshape(-1)[~test])
            oof[test] = _predict(x[test], w)
        head = _fit(joint_features(mass, oof.reshape(n, k), domain), correct.all(1))
        return cls(_fit(x, correct.reshape(-1)), head)

    def predict(self, mass, marginal, domain):
        p = _predict(field_features(marginal, domain), self.field).reshape(marginal.shape)
        joint = _predict(joint_features(mass, p, domain), self.joint)
        return p, np.minimum(joint, p.min(1))


def latency_cutoff(gains, fast, slow, limit):
    """Choose positive predicted gain subject to the observed single-request p95."""
    gains, fast, slow = map(np.asarray, (gains, fast, slow))
    if not (gains.shape == fast.shape == slow.shape) or gains.ndim != 1 or not len(gains):
        raise ValueError("expected matched costs")
    # Reserve one of the five tail slots in a 100-case validation batch.
    max_calls = int(0.04 * len(gains))
    best = 0.0
    cutoff = None
    for t in np.unique(gains[gains > 0.02]):
        use = gains >= t
        if use.sum() > max_calls:
            continue
        p95 = np.percentile(np.where(use, slow, fast), 95)
        utility = gains[use].sum()
        if p95 <= limit and utility > best:
            best, cutoff = utility, float(t)
    return cutoff


class TailGate:
    """Cap expensive requests in any rolling block of 100, independently per stream."""

    def __init__(self, cutoff):
        from collections import deque

        self.cutoff = cutoff
        self.queue = deque()
        self.index = 0

    def choose(self, gain):
        while self.queue and self.queue[0] <= self.index - 100:
            self.queue.popleft()
        use = self.cutoff is not None and gain >= self.cutoff and len(self.queue) < 4
        if use:
            self.queue.append(self.index)
        self.index += 1
        return bool(use)
