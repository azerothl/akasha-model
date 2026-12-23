"""Chronological BPI 2012 windows, using only timestamps and completed activity names."""

import gzip
import hashlib
import math
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

DIGEST = "5cd9cc16b9bcb20bd4aae45666a5d87479ddbf47e6371618b6ad217174cecdf3"
CUTS = [
    datetime(y, m, 1, tzinfo=timezone.utc).timestamp()
    for y, m in ((2011, 10), (2011, 12), (2012, 1), (2012, 2), (2012, 3))
]
HORIZON = 48 * 3600
END = "<none>"


def xes_timestamp(value):
    """Python 3.10 requires an explicit UTC offset for the XES suffix Z."""
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return datetime.fromisoformat(value).timestamp()


def traces(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("use the original compressed 4TU BPI Challenge 2012 file, version 1")
    with gzip.open(path) as f:
        for _, node in ET.iterparse(f):
            if node.tag.endswith("}trace"):
                events = []
                for event in node.findall("{*}event"):
                    d = {v.get("key"): v.get("value") for v in event}
                    if d["lifecycle:transition"].lower() == "complete":
                        events.append((xes_timestamp(d["time:timestamp"]), d["concept:name"]))
                yield events
                node.clear()


def example(events, cuts=CUTS, *, observation=6):
    if not 1 <= observation <= 6:
        raise ValueError("observation must be in [1,6]")
    if len(events) < observation:
        return None
    if any(a[0] > b[0] for a, b in zip(events, events[1:], strict=False)):
        raise ValueError("event order")
    now = events[observation - 1][0]
    split = next(
        (
            i
            for i, (lo, hi) in enumerate(zip(cuts, cuts[1:], strict=False))
            if lo <= now and now + HORIZON < hi
        ),
        None,
    )
    if split is None:
        return None
    # Consume the entire timestamp before making a prediction.
    observed = [e for e in events if e[0] <= now][-6:]
    observed = [(observed[0][0], "<start>")] * (6 - len(observed)) + observed
    future = [e[1] for e in events if now < e[0] <= now + HORIZON]
    target = tuple((future + [END, END])[:2])
    texts = tuple(
        a[1] + " then " + b[1] for a, b in zip(observed[::2], observed[1::2], strict=True)
    )
    gaps = tuple(math.log1p(now - e[0]) / 16 for e in observed[:-1])
    return split, texts, gaps, observed[-1][1], target
