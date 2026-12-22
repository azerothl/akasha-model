"""Extract only activity names and UTC timestamps from verified XES archives."""

import gzip
import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .cascade_data import CUTS, DIGEST
else:
    from cascade_data import CUTS, DIGEST

ROOT = Path("runs/stream")
FILES = {
    "loans": (Path("runs/cascade/bpi.xes.gz"), DIGEST),
    "fines": (
        ROOT / "fines.xes.gz",
        "dc9e0e65c964c8ce2a720687ecf17d8204a5cced5db2267c717ed39ada665da8",
    ),
    "travel": (
        ROOT / "travel.xes.gz",
        "b527c8d06255f4312c6ce8f36f7f4110243d84fd6ca48583cd9b80896c601494",
    ),
}


def traces(name):
    yield from archive(*FILES[name])


def archive(path, digest, include_states=False):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unexpected archive for {path.name}")
    with gzip.open(path) as f:
        for _, node in ET.iterparse(f):
            if node.tag.rsplit("}", 1)[-1] != "trace":
                continue
            events = []
            for event in node:
                if event.tag.rsplit("}", 1)[-1] != "event":
                    continue
                d = {
                    v.get("key"): v.get("value")
                    for v in event
                    if v.get("key") in ("concept:name", "time:timestamp", "lifecycle:transition")
                }
                if include_states:
                    activity = d["concept:name"] + " " + d["lifecycle:transition"]
                    events.append(
                        (datetime.fromisoformat(d["time:timestamp"]).timestamp(), activity)
                    )
                elif d.get("lifecycle:transition", "complete").lower() == "complete":
                    events.append(
                        (datetime.fromisoformat(d["time:timestamp"]).timestamp(), d["concept:name"])
                    )
            node.clear()
            if events:
                yield sorted(events, key=lambda e: e[0])


def pairs_at(events, now):
    history = [v for ts, v in events if ts <= now][-6:]
    history = ["<start>"] * (6 - len(history)) + history
    return tuple(a + " then " + b for a, b in zip(history[::2], history[1::2], strict=True))


def windows(events, cutoff):
    """Include all events at a tied instant. Never predict a label crossing the cutoff."""
    seen = set()
    for ts, _ in events:
        if ts >= cutoff or ts in seen:
            continue
        seen.add(ts)
        later = [v for t, v in events if ts < t < cutoff]
        if len(later) >= 2:
            yield pairs_at(events, ts), later[0] + " then " + later[1]


def main():
    for name in FILES:
        count = 0
        items = set()
        samples = 0
        with (ROOT / f"{name}.jsonl").open("w", encoding="utf8") as out:
            for events in traces(name):
                count += 1
                items.update(v for _, v in events)
                if name == "travel":
                    if len(events) >= 6:
                        samples += 1
                    out.write(json.dumps(events) + "\n")
                else:
                    cutoff = (
                        CUTS[1]
                        if name == "loans"
                        else datetime(2015, 1, 1, tzinfo=timezone.utc).timestamp()
                    )
                    if events[0][0] < CUTS[0] and name == "loans":
                        continue
                    if name == "loans" and (len(events) < 6 or events[5][0] + 48 * 3600 >= cutoff):
                        continue
                    for x, y in windows(events, cutoff):
                        samples += 1
                        out.write(json.dumps([x, y]) + "\n")
        print(name, count, len(items), samples, flush=True)


if __name__ == "__main__":
    main()
