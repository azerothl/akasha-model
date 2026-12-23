"""One timestamp per case. Only the observed prefix can influence time features."""

import math
from collections import Counter
from datetime import datetime, timezone

if __package__:
    from .blend_cases import DAY, example, loan
else:
    from blend_cases import DAY, example, loan


def clock(events, now):
    times = sorted(t for t, *_ in events if t <= now)
    if not times:
        raise ValueError("landmark before first event")
    stamp = datetime.fromtimestamp(now, timezone.utc)
    angle = math.tau * (stamp.hour + stamp.minute / 60) / 24
    age = now - times[0]
    gaps = [now - times[-1], *(a - b for a, b in zip(times[:0:-1], times[-2::-1], strict=True))]
    values = [math.log1p(age) / 14, math.log1p(len(times)) / 4, math.cos(angle), math.sin(angle)]
    values.extend(stamp.weekday() == j for j in range(7))
    for delta in (gaps + [None] * 4)[:4]:
        values.extend(
            (
                delta is not None,
                0 if delta is None else math.log1p(delta) / 14,
                delta == 0,
                delta is not None and delta >= DAY,
            )
        )
    return tuple(values)


def collect(source, events, cuts):
    """The event-index and 48-hour cohorts are alternative views of cases."""
    groups = {view: ([], Counter()) for view in ("event", "48h")}
    loans = source == "loans"
    for trace in events:
        for view, (records, bank) in groups.items():
            at = trace[0][0] + 2 * DAY if view == "48h" else None
            item = loan(trace, at=at) if loans else example(trace, cuts, at=at)
            if item is None:
                continue
            i, x, y = item
            now = trace[3 if loans else 2][0] if at is None else at
            if i == 0:
                end = now + (7 if loans else 14) * DAY
                future = [a for _, a in sorted((t, a) for t, a, *_ in trace if now < t <= end)]
                bank.update(
                    a + " then " + b for a, b in zip(future[::2], future[1::2], strict=False)
                )
            records.append((now, i, x, y, clock(trace, now)))
    for view, (records, bank) in groups.items():
        records.sort(key=lambda r: r[0])
        yield view, records, sorted(t for t, _ in bank.most_common(256))
