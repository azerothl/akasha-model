"""Evaluate the frozen pilot criteria from retained measurements."""

import json
from pathlib import Path
from statistics import mean


def report(folder):
    def read(name):
        return list(
            map(json.loads, (folder / f"{name}.jsonl").read_text(encoding="utf-8-sig").splitlines())
        )

    timings = read("time")
    quality = read("quality")
    for api in (False, True):
        by_arm = {}
        for arm in ("v0", "continuous"):
            for mode in ("eager", "prepared", "graph"):
                runs = [
                    r for r in timings if (r["canonical"], r["arm"], r["mode"]) == (api, arm, mode)
                ]
                if sorted(r["seed"] for r in runs) != [17, 29, 41] or any(
                    r["n"] != 512 for r in runs
                ):
                    raise ValueError("incomplete timing cohort")
                if any(r["mismatches"] or not 0 <= r["max_error"] <= 1e-5 for r in runs):
                    raise ValueError("acceleration failed parity")
                ms = [mean(r["ms"][i] for r in runs) for i in range(3)]
                by_arm[arm, mode] = ms
                print(json.dumps(dict(api=api, arm=arm, mode=mode, ms=ms)))
        for start in [320] if api else [192, 320]:

            def row(arm, cohort=start, canonical=api):
                (result,) = [
                    r
                    for r in quality
                    if (r["arm"], r["cohort"], r["api"]) == (arm, cohort, canonical)
                ]
                return result

            base, candidate = row("v0"), row("continuous")
            checks = dict(
                gain=candidate["paired"][1] > 0,
                brier=candidate["brier"] <= base["brier"] + 0.01,
                false_ready=sum(candidate["false"]) <= sum(base["false"]),
                coverage=candidate["ready"] >= base["ready"] - 0.02,
                latency=by_arm["continuous", "graph"][1] <= 2 * by_arm["v0", "graph"][1],
            )
            print(
                json.dumps(
                    dict(api=api, cohort=start, checks=checks, synthetic_pass=all(checks.values()))
                )
            )


if __name__ == "__main__":
    report(Path("runs/continuous"))
