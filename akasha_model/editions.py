"""Rank versions from structural source cues and relative time, before tokenization."""

import re
from dataclasses import dataclass

import numpy as np

from .stream_risk import _fit

ROLES = ("active", "primary", "replica", "archived", "outdated")
PAIR = re.compile(r"^\[([\w-]+)\] (.+?) \[([\w-]+)\] (.+)$", re.S)


def record_key(context):
    return next((k for k in ("thread", "invoice", "alert", "trace_summary") if k in context), None)


def value(context, key):
    return context[key][-1]["text"] if key == "thread" else context[key]


def replace_value(context, key, v):
    if key == "thread":
        thread = context[key]
        v = [*thread[:-1], dict(thread[-1], text=v)]
    return {**context, key: v}


def features(role, root, age):
    return np.array([float(role == r) for r in ROLES] + [float(root), float(age)])


@dataclass
class EditionRanker:
    weights: np.ndarray
    keys: dict

    @classmethod
    def fit(cls, rows):
        # Only inspect training schema. Synthetic comparisons include trusted
        # snapshots that are older than an untrusted cache and both orderings.
        keys = {}
        x, y = [], []
        for i, row in enumerate(rows):
            c = row["context"]
            key = record_key(c)
            if key and key != "thread":
                keys.setdefault(key, set()).update(c[key])
            mode = i % 6
            older, newer = (
                ("primary", "primary"),
                ("replica", "replica"),
                ("replica", "primary"),
                ("primary", "replica"),
                ("archived", "active"),
                ("outdated", "active"),
            )[mode]
            a = features(newer, False, 1) - features(older, False, 0)
            b = features("", True, 0) - features(("archived", "outdated", "")[i % 3], False, 0)
            x.extend((a, -a, b, -b))
            y.extend((mode != 3, mode == 3, True, False))
        if not x:
            raise ValueError("need training rows")
        return cls(_fit(np.array(x), np.array(y)), {k: sorted(v) for k, v in keys.items()})

    def choose(self, versions):
        """Use ordinal time, keep ties unresolved and ignore item position."""
        if len(versions) != 2:
            return None
        a, b = versions
        if not all(
            isinstance(v, dict)
            and isinstance(v.get("revision"), int)
            and isinstance(v.get("source"), str)
            and "value" in v
            for v in versions
        ):
            return None
        delta = int(a["revision"] > b["revision"]) - int(a["revision"] < b["revision"])
        diff = features(a["source"], False, delta) - features(b["source"], False, 0)
        margin = diff @ self.weights
        return None if abs(margin) < 0.2 else (0 if margin > 0 else 1)

    def filter(self, row):
        """Only change the latest typed observation. Never execute an action."""
        c = row["context"]
        key = record_key(c)
        if key is None:
            return row
        current = value(c, key)
        versions = c.get("revisions")
        if isinstance(versions, list):
            winner = self.choose(versions)
            if winner is None:
                return row
            replacement = versions[winner]["value"]
            if not isinstance(replacement, type(current)):
                return row
            c = {k: v for k, v in c.items() if k != "revisions"}
        elif key == "thread":
            match = PAIR.fullmatch(current)
            if not match:
                return row
            left, a, right, b = match.groups()
            diff = (features(left, False, 0) - features(right, False, 0)) @ self.weights
            if abs(diff) < 0.2:
                return row
            replacement = a if diff > 0 else b
        else:
            known = self.keys.get(key, ())
            # An unknown scalar can be a new business field. Only inspect
            # competing subrecords with overlapping schema.
            extra = [
                k
                for k, v in current.items()
                if k not in known and isinstance(v, dict) and any(field in known for field in v)
            ]
            if len(extra) != 1:
                return row
            source = extra[0]
            diff = (features("", True, 0) - features(source, False, 0)) @ self.weights
            if abs(diff) < 0.2:
                return row
            replacement = (
                {k: v for k, v in current.items() if k != source} if diff > 0 else current[source]
            )
        return dict(row, context=replace_value(c, key, replacement))
