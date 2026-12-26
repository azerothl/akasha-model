"""Stream a pinned public support sample. Persist only a local hashed classifier."""

import csv
import io
import json
import random
import urllib.request
from collections import defaultdict
from email.utils import parsedate_to_datetime
from itertools import islice
from pathlib import Path

import numpy as np

from akasha_model.turns import Speaker, indices

ROOT = Path("runs/coadapt")
REV = "b03fa0a7d338f210f7bae9ff9fdbe0f36d62a8b4"
URL = f"https://huggingface.co/datasets/SunidhiSriram/twcs/resolve/{REV}/twcs.csv"


def sample(n=80000):
    req = urllib.request.Request(URL, headers={"Range": "bytes=0-20971519"})
    with urllib.request.urlopen(req, timeout=90) as raw:
        reader = csv.DictReader(
            io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")
        )
        records = {}
        for r in islice(reader, n):
            ts = int(parsedate_to_datetime(r["created_at"]).timestamp())
            inbound = r["inbound"].casefold()
            assert inbound in ("true", "false")
            records[r["tweet_id"]] = (
                r["in_response_to_tweet_id"],
                ts,
                indices(r["text"]),
                inbound == "true",
            )
        if len(records) != n:
            raise ValueError(f"incomplete pinned sample with {len(records)} unique turns")
    return records


def split(records):
    groups = defaultdict(list)
    for key, (_, ts, bag, label) in records.items():
        seen = set()
        root = key
        while root in records and root not in seen and records[root][0]:
            seen.add(root)
            root = records[root][0]
        if root in records and root not in seen:
            groups[root].append((ts, bag, label))
    dates = sorted(min(t[0] for t in group) for group in groups.values())
    cutoff = dates[4 * len(dates) // 5]
    train = [group for group in groups.values() if max(r[0] for r in group) < cutoff]
    test = [group for group in groups.values() if min(r[0] for r in group) >= cutoff]
    return train, test, len(groups) - len(train) - len(test), cutoff


def audit(model, test):
    correct = total = latest = accepted = hits = threads = 0
    rng = random.Random(39)
    for group in test:
        rows = list(group)
        rng.shuffle(rows)
        inferred = []
        customers = []
        for i, (ts, bag, label) in enumerate(rows):
            pred = model.confidence(bag) >= 0.5
            total += 1
            correct += int(pred == label)
            if label:
                customers.append((ts, i))
            if pred:
                inferred.append((ts, i))
        if not customers or len(customers) == len(rows) or len({v[0] for v in rows}) != len(rows):
            continue
        threads += 1
        target = max(customers)[1]
        latest += int(max(range(len(rows)), key=lambda i: rows[i][0]) == target)
        if inferred:
            accepted += 1
            hits += int(max(inferred)[1] == target)
    return dict(
        test_turns=total,
        correct=correct,
        mixed_threads=threads,
        last=latest,
        accepted=accepted,
        hits=hits,
    )


def main():
    train, test, dropped, cutoff = split(sample())
    data = [(bag, y) for group in train for _, bag, y in group]
    model = Speaker.fit(data)
    ROOT.mkdir(exist_ok=True, parents=True)
    np.save(ROOT / "speaker.npy", model.weights, allow_pickle=False)
    print(
        json.dumps(
            dict(
                train_threads=len(train),
                test_threads=len(test),
                dropped=dropped,
                train_turns=len(data),
                cutoff=cutoff,
                **audit(model, test),
            )
        )
    )


if __name__ == "__main__":
    main()
