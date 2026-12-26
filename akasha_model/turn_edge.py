"""Learn whether adjacent messages are continuations from observable text alone."""

import re
from dataclasses import dataclass

import numpy as np

from .dialogue import Dialogue


def cues(a, b):
    def surface(s):
        return [
            min(len(s), 160) / 160,
            s.endswith((".", "?", "!")),
            s.endswith(","),
            "?" in s,
            "!" in s,
            any(v.isdigit() for v in s),
            s[:1].islower(),
            s[:1].isupper(),
            len(s.split()) <= 3,
        ]

    left, right = (set(re.findall(r"\w+", v.casefold())[:48]) for v in (a, b))
    return [
        1.0,
        *surface(a),
        *surface(b),
        len(left & right) / max(1, len(left | right)),
        "?" in a and "?" not in b,
        not a.endswith((".", "!", "?")) and b[:1].islower(),
    ]


def fit_edges(examples):
    examples = list(examples)
    x = np.array([cues(a, b) for a, b, _ in examples], dtype=float)
    y = np.array([same for _, _, same in examples], dtype=float)
    if not len(y) or y.min() == y.max():
        raise ValueError("need both speaker changes and continuations")
    w = np.zeros(x.shape[1])
    for _ in range(15):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        h = x.T @ ((p * (1 - p))[:, None] * x) + 2 * np.eye(len(w))
        w += np.linalg.solve(h, x.T @ (y - p) - 2 * w)
    return w


@dataclass
class EdgeDialogue(Dialogue):
    edge: np.ndarray | None = None

    def continuation(self, a, b):
        if self.edge is None:
            raise ValueError("untrained transition")
        return 1 / (1 + np.exp(-np.clip(cues(a, b) @ self.edge, -20, 20)))

    def transition(self, previous, current):
        same = self.continuation(previous["text"], current["text"])
        return np.log([[same, 1 - same], [1 - same, same]])
