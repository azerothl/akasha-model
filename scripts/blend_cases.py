"""Leak-resistant text groups and time windows shared by independent audits."""

import hashlib
from collections import Counter

if __package__:
    from .cascade_data import CUTS
    from .dispatch_outcomes import DAY, example
    from .stream_data import pairs_at
else:
    from cascade_data import CUTS
    from dispatch_outcomes import DAY, example
    from stream_data import pairs_at


def loan(events, *, at=None):
    if not events or (at is None and len(events) < 4) or (at is not None and at < events[0][0]):
        return None
    now = events[3][0] if at is None else at
    split = next(
        (i for i in range(4) if CUTS[i] <= events[0][0] and now + 7 * DAY < CUTS[i + 1]), None
    )
    if split is None:
        return None
    seen = sorted((t, a) for t, a in events if t <= now)
    future = [(t, a) for t, a in events if now < t <= now + 7 * DAY]
    flags = (
        any(t <= now + DAY for t, _ in future),
        len(future) >= 3,
        any(a == "A_DECLINED" for _, a in future),
        any(a == "O_SENT" for _, a in future),
        any(a == "A_CANCELLED" for _, a in future),
    )
    return split, pairs_at(seen, now), sum(int(v) << j for j, v in enumerate(flags))


def cohort(source, events, cuts):
    rows = []
    bank = Counter()
    for trace in events:
        item = loan(trace) if source == "loans" else example(trace, cuts)
        if item is None:
            continue
        i, x, y = item
        now = trace[3 if source == "loans" else 2][0]
        if i == 0:
            end = now + (7 if source == "loans" else 14) * DAY
            future = [a for _, a in sorted((t, a) for t, a, *_ in trace if now < t <= end)]
            bank.update(a + " then " + b for a, b in zip(future[::2], future[1::2], strict=False))
        rows.append((now, i, x, y))
    rows.sort(key=lambda r: r[0])
    return rows, sorted(t for t, _ in bank.most_common(256))


def unique(rows, official):
    seen = set()
    for test, text, y in rows:
        key = " ".join(text.casefold().split())
        if key in seen or not key:
            continue
        seen.add(key)
        bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
        if test:
            part = 3
        elif official:
            part = 0 if bucket < 60 else 1 if bucket < 80 else 2
        else:
            part = 0 if bucket < 55 else 1 if bucket < 65 else 2 if bucket < 80 else 3
        yield part, text, y
