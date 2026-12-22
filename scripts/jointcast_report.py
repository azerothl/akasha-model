"""Check both frozen GPU replays against the original default qualification gates."""

import json
import math
import sys
from pathlib import Path
from statistics import mean


def records(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.startswith("{")]


def compare(official, first, second, seeds=(17, 29, 41), *, tags=None):
    """Screen candidates without changing defaults or pooling certification sets."""
    runs = [[r for r in rows if "full" in r] for rows in (first, second)]
    for run in runs:
        if sorted(r["seed"] for r in run) != sorted(seeds):
            raise ValueError("incomplete or duplicated replay")
        run.sort(key=lambda r: r["seed"])
    names = set(runs[0][0]["full"])
    if "v0" not in names:
        raise ValueError("missing default")
    for a, b in zip(*runs, strict=True):
        for key in ("full", "accepted", "emitted"):
            if set(a[key]) != names or set(b[key]) != names:
                raise ValueError("different model sets")
        if a["accepted"] != b["accepted"] or a["emitted"] != b["emitted"]:
            raise ValueError("inconsistent frozen policies")
    stats = {}
    for k in sorted(names):
        tag = k if k in ("v0", "plain") else "adapt_" + k
        tag = (tags or {}).get(k, tag)
        rows = [r for r in official if r.get("arm") == tag]
        if sorted(r["seed"] for r in rows) != sorted(seeds):
            raise ValueError(f"missing or repeated qualification for {k}")
        p95 = [mean(r["full"][k][1] for r in run) for run in runs]
        brier = mean(r["calibrated"] for r in rows)
        if not (
            math.isfinite(brier)
            and 0 <= brier <= 1
            and all(math.isfinite(x) and x > 0 for x in p95)
        ):
            raise ValueError("invalid metric")
        stats[k] = dict(
            exact=sum(r["hits"] for r in rows),
            fields=sum(r["fields"] for r in rows),
            brier=brier,
            p95=p95,
            accepted=sum(r["accepted"][k] for r in runs[0]),
            emitted=sum(r["emitted"][k] for r in runs[0]),
        )
    ref = stats["v0"]
    for k, m in stats.items():
        m["within_latency"] = all(x <= 2 * y for x, y in zip(m["p95"], ref["p95"], strict=True))
        m["within_brier"] = m["brier"] <= ref["brier"] + 0.01
        m["joint_coverage"] = all(r["accepted"][k] > 0 for r in runs[0])
    return stats


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/jointcast")
    data = [records(root / f"{stem}.txt") for stem in ("official", "replay", "repeat")]
    print(json.dumps(compare(*data), indent=2))
