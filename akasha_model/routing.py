"""Small cost-sensitive trees for dispatch before any expert is evaluated."""

import json
import re
from pathlib import Path
from zlib import crc32

import numpy as np

from .sequence import serialize_state

ARMS = ("v0", "bound", "latent")
FIELD = re.compile(r'\w+="(?:[^"\\]|\\.)*"|\w+=\S+')
WORD = re.compile(r"\w+")


def describe(state):
    text = serialize_state(state).casefold()
    fields = FIELD.findall(text)
    bare = FIELD.sub(" ", text)
    words = WORD.findall(bare)
    hist = [0] * 32
    for word in words:
        hist[crc32(word.encode()) % 32] += 1
    return [
        len(text),
        len(fields),
        len(words),
        len(set(words)),
        text.count('"'),
        text.count("."),
        text.count(","),
        text.count(":"),
        text.count("["),
        len(text.split("=")[0]),
        len(text.rsplit("=", 1)[-1]),
        *hist,
    ]


def fit_tree(rows, costs, *, depth=4, minimum=16):
    """Regress per-expert regret. Leaf action minimizes mean empirical cost."""
    x, y = np.asarray(rows, float), np.asarray(costs, float)
    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or len(x) == 0
        or not y.shape[1]
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or minimum < 1
        or depth < 0
    ):
        raise ValueError("invalid routing examples")
    y = y - y.min(1, keepdims=True)

    def grow(idx, budget):
        total = y[idx].sum(0)
        leaf = int(total.argmin())
        n = len(idx)
        if not budget or n < 2 * minimum:
            return leaf
        best = 1.0e-9
        split = None
        for j in range(x.shape[1]):
            order = idx[np.argsort(x[idx, j], kind="stable")]
            values = x[order, j]
            k = np.flatnonzero(values[1:] != values[:-1]) + 1
            k = k[(k >= minimum) & (n - k >= minimum)]
            if not len(k):
                continue
            left = y[order].cumsum(0)[k - 1]
            gains = (
                (left**2).sum(1) / k + ((total - left) ** 2).sum(1) / (n - k) - (total**2).sum() / n
            )
            i = gains.argmax()
            if gains[i] > best:
                best = gains[i]
                pos = k[i]
                split = (j, float(values[pos - 1]), order[:pos], order[pos:])
        if split is None:
            return leaf
        j, cut, a, b = split
        lo, hi = grow(a, budget - 1), grow(b, budget - 1)
        return leaf if lo == hi == leaf else [j, cut, lo, hi]

    return grow(np.arange(len(x)), depth)


def choose(tree, row):
    while isinstance(tree, list):
        j, cut, left, right = tree
        tree = left if row[j] <= cut else right
    return tree


class Router:
    def __init__(self, tree):
        def validate(node, depth):
            if type(node) is int and 0 <= node < len(ARMS):
                return
            if depth > 16 or not isinstance(node, list) or len(node) != 4:
                raise ValueError("invalid route")
            j, t, a, b = node
            if (
                type(j) is not int
                or not 0 <= j < len(describe(""))
                or type(t) not in (int, float)
                or not np.isfinite(t)
            ):
                raise ValueError("invalid split")
            validate(a, depth + 1)
            validate(b, depth + 1)

        validate(tree, 0)
        self.tree = tree

    def save(self, path):
        Path(path).write_text(
            json.dumps(dict(version=1, arms=ARMS, tree=self.tree)), encoding="utf8"
        )

    @classmethod
    def load(cls, path):
        doc = json.loads(Path(path).read_text(encoding="utf8"))
        if doc.get("version") != 1 or doc.get("arms") != list(ARMS):
            raise ValueError("incompatible routing policy")
        return cls(doc["tree"])

    def select(self, state):
        return ARMS[choose(self.tree, describe(state))]

    def dispatch(self, state, experts):
        arm = self.select(state)
        return arm, experts[arm](state)


class PreparedRouter:
    """Bind all three frozen Tiny experts to the same label-free schema.

    Returns the selected branch and probabilities in the caller's option
    order. The caller still applies its planner and gate.
    """

    def __init__(self, router, models, questions, groups=(), *, graph=False):
        from .continuous import PreparedSchema
        from .decision import DecisionModel
        from .hybrid import Hybrid

        if set(models) != set(ARMS) or not isinstance(models["v0"], DecisionModel):
            raise ValueError("expected V0, bound and latent models")
        for arm, depth in (("bound", 1), ("latent", 4)):
            m = models[arm]
            if not isinstance(m, Hybrid) or m.variant != arm or m.depth != depth:
                raise ValueError("mismatched expert or refinement depth")
        if len({next(m.parameters()).device for m in models.values()}) != 1:
            raise ValueError("models must share a device")
        questions = list(questions)
        groups = [list(group) for group in groups]
        self.router = router
        self.experts = {
            arm: PreparedSchema(models[arm], questions, groups, graph=graph).probabilities
            for arm in ARMS
        }

    def predict(self, state):
        return self.router.dispatch(state, self.experts)
