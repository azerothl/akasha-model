"""Check ambiguous roles in real XES histories with no personal identifiers."""

import gzip
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from itertools import groupby

if __package__:
    from .cascade_data import xes_timestamp
else:
    from cascade_data import xes_timestamp


def cases(path, digest):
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
                props = {
                    v.get("key"): v.get("value")
                    for v in event
                    if v.get("key") in ("org:role", "concept:name", "time:timestamp")
                }
                role = props.get("org:role")
                # Labels can appear verbatim at the end of activity names.
                name = re.split(r"\s+by\s+", props["concept:name"], maxsplit=1, flags=re.I)[
                    0
                ].casefold()
                ts = xes_timestamp(props["time:timestamp"])
                events.append((ts, name, role))
            node.clear()
            if events:
                yield sorted(events, key=lambda e: e[0])


def histories(events):
    # Previous two strictly earlier time steps. Tied events form an unordered set.
    context = ()
    for _, group in groupby(events, key=lambda e: e[0]):
        group = list(group)
        for _, action, role in group:
            if role and role not in ("UNDEFINED", "MISSING"):
                yield action, context, role
        context = (*context, tuple(sorted({r[1] for r in group})))[-2:]


def evaluate(stream, cuts):
    activities = defaultdict(Counter)
    prefix = defaultdict(Counter)
    held = []
    train_cases = test_cases = 0
    for events in stream:
        if cuts[0] <= events[0][0] and events[-1][0] < cuts[1]:
            train_cases += 1
            for action, context, role in histories(events):
                activities[action][role] += 1
                prefix[action, context][role] += 1
        elif cuts[3] <= events[0][0] and events[-1][0] < cuts[4]:
            test_cases += 1
            held.extend(histories(events))
    # Restrict to activities with multiple observed roles in training.
    total = activity_hits = context_hits = accepted = correct = 0
    for action, context, role in held:
        base = activities[action]
        if len(base) < 2:
            continue
        total += 1
        activity_hits += int(base.most_common(1)[0][0] == role)
        counts = prefix[action, context]
        scores = {r: counts[r] + 10 * n / sum(base.values()) for r, n in base.items()}
        selected = max(scores, key=scores.get)
        context_hits += int(selected == role)
        if scores[selected] >= 0.95 * sum(scores.values()):
            accepted += 1
            correct += int(selected == role)
    return dict(
        train_cases=train_cases,
        test_cases=test_cases,
        known=len(held),
        ambiguous=total,
        activity_hits=activity_hits,
        context_hits=context_hits,
        accepted=accepted,
        correct=correct,
    )


if __name__ == "__main__":
    from foresight_data import PAYMENTS
    from foresight_data import ROOT as FORESIGHT
    from scaleup_transfer import DIGEST
    from scaleup_transfer import ROOT as SCALE
    from stream_data import FILES
    from stream_transfer import travel_cuts

    for name, args in [
        ("payments", (FORESIGHT / "payments.xes.gz", PAYMENTS)),
        ("domestic", (SCALE / "domestic.xes.gz", DIGEST)),
        ("travel", FILES["travel"]),
    ]:
        print(json.dumps(dict(process=name, **evaluate(cases(*args), travel_cuts()))), flush=True)
