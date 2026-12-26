"""Reconstruct paired horizons while retaining the previous training boundaries."""

import json
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .stream_data import CUTS, archive, pairs_at, traces
    from .stream_data import ROOT as STREAM
else:
    from stream_data import CUTS, archive, pairs_at, traces
    from stream_data import ROOT as STREAM

ROOT = Path("runs/foresight")
PAYMENTS = "028e2d645153190200b2ea998747efa02cf1beb6f83db62598963cf391f114b1"


def forecast_at(events, ts, cutoff):
    later = [v for t, v in events if ts < t < cutoff][:6]
    if len(later) < 2:
        return None
    labels = [later[j] + " then " + later[j + 1] if j + 1 < len(later) else None for j in (0, 2, 4)]
    return pairs_at(events, ts), labels


def horizons(events, cutoff):
    """Each future target is a pair. An incomplete pair has no training label."""
    for i, (ts, _) in enumerate(events):
        if ts >= cutoff:
            break
        if i and events[i - 1][0] == ts:
            continue
        row = forecast_at(events, ts, cutoff)
        if row is None:
            break
        yield row


def loan_windows():
    for events in traces("loans"):
        if events[0][0] < CUTS[0] or len(events) < 6 or events[5][0] + 48 * 3600 >= CUTS[1]:
            continue
        yield from horizons(events, CUTS[1])


def all_windows(rows, cutoff):
    for events in rows:
        yield from horizons(events, cutoff)


def main():
    from scaleup_fit import DIGEST
    from scaleup_fit import ROOT as PREVIOUS

    ROOT.mkdir(exist_ok=True, parents=True)
    incidents = archive(PREVIOUS / "incidents.xes.gz", DIGEST, include_states=True)
    cutoff = datetime(2015, 1, 1, tzinfo=timezone.utc).timestamp()
    for name, rows, path in (
        ("loans", loan_windows(), STREAM),
        ("fines", all_windows(traces("fines"), cutoff), STREAM),
        ("incidents", all_windows(incidents, float("inf")), PREVIOUS),
    ):
        counts = [0, 0, 0]
        with (
            (path / f"{name}.jsonl").open(encoding="utf8") as previous,
            (ROOT / f"{name}.jsonl").open("w", encoding="utf8") as dest,
        ):
            for (x, y), line in zip(rows, previous, strict=True):
                if json.loads(line) != [list(x), y[0]]:
                    raise ValueError(f"{name} diverges from original windows")
                print(json.dumps([x, y]), file=dest)
                for i, v in enumerate(y):
                    counts[i] += v is not None
        print(name, counts, flush=True)


if __name__ == "__main__":
    main()
