"""Run or summarize the preregistered pilot without committing experiment logs."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from akasha_model.hybrid_bench import family_scores, paired, pilot_cases, pilot_metadata


def variants():
    yield "v0", "v0", []
    yield "v1", "v1", []
    for name in ("v2", "untied"):
        for depth in (2, 4):
            yield f"{name}-{depth}", name, ["--depth", str(depth)]
    yield "v2-matched", "v2", ["--depth", "2", "--coherence", ".1"]
    for name in ("v3", "v4"):
        for suffix, extra in (("full", []), ("ce", ["--ce"]), ("no-level", ["--levels", "0"])):
            yield f"{name}-{suffix}", name, ["--coherence", ".1", *extra]
        yield f"{name}-no-joint", name, []
    yield "continuous", "continuous", ["--coherence", ".1"]
    for name in ("v2", "v4"):
        yield "v5-" + name, name, []


def delivered_summary(reports):
    """Pool equal-sized seed runs. Conditional error is weighted by accepted count."""
    fields = np.mean([r.get("delivered_fields", r["fields"]) for r in reports], axis=0)
    curves = [r.get("delivered_risk", r["risk"]) for r in reports]
    points = []
    for threshold in ("0.0", "0.5", "0.7", "0.9"):
        observations = [curve[threshold] for curve in curves]
        mass = sum(c for c, _ in observations)
        errors = sum(c * risk for c, risk in observations if c > 0)
        points.append((mass / len(reports), errors / mass if mass else None))
    return fields, points


def print_details(rows):
    print("\n| Model | Tool | File | Risk | Allowed | Urgent | Ready | Frozen | State bytes |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, reports in rows:
        fields, _ = delivered_summary(reports)
        numbers = " | ".join(f"{value:.3f}" for value in fields)
        ready = round(256 * sum(r["ready"] for r in reports))
        print(
            f"| {label} | {numbers} | {ready} | {reports[0]['frozen']} | {reports[0]['model_bytes']} |"
        )
    print("\n| Model | 0 | 0.5 | 0.7 | 0.9 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for label, reports in rows:
        _, points = delivered_summary(reports)
        numbers = " | ".join(
            f"{c:.3f} / {risk:.3f}" if risk is not None else "0 / NA" for c, risk in points
        )
        print(f"| {label} | {numbers} |")


def results(folder, *, details=False):
    summaries = []
    test = pilot_cases()[-1]
    metadata = None
    for name, _, _ in variants():
        rows = [json.loads(line) for line in (folder / (name + ".jsonl")).read_text().splitlines()]
        if metadata is None:
            if not rows or "device" not in rows[0]:
                raise ValueError("missing split metadata, rerun the pilot")
            metadata = pilot_metadata(rows[0]["device"], 160)
        if any(row.get(k) != v for row in rows for k, v in metadata.items()):
            raise ValueError(f"{name} incompatible splits, device, budget or case order")
        for cost in [0.0, 0.05] if name.startswith("v5") else [None]:
            samples = [r for r in rows if r.get("cost") == cost]
            if [r["seed"] for r in samples] != [17, 29, 41]:
                raise ValueError(f"{name} incomplete or misaligned")
            mean = {
                key: np.mean([s["report"][key] for s in samples], axis=0)
                for key in (
                    "exact",
                    "brier",
                    "conflict",
                    "ready",
                    "false_ready",
                    "ms",
                    "passes",
                    "parameters",
                    "model_bytes",
                    "fields",
                    "brier_fields",
                )
            }
            hits = np.mean([s["hits"] for s in samples], axis=0)
            if hits.shape != (128,) or not np.isclose(hits.mean(), mean["exact"]):
                raise ValueError("invalid paired group scores")
            hits = family_scores(test, hits)
            if name == "v0":
                base, ref = hits, mean
            delta, low, high = paired(hits - base)
            passed = (
                low > 0
                and mean["brier"] <= ref["brier"] + 0.01
                and mean["false_ready"] <= ref["false_ready"]
                and mean["ready"] >= ref["ready"] - 0.02
                and mean["ms"][1] <= 2 * ref["ms"][1]
            )
            label = name + ("-cost" if cost else "")
            summaries.append((label, [s["report"] for s in samples]))
            peak = max(s["report"]["peak_bytes"] or 0 for s in samples)
            print(
                f"| {label} | {mean['exact']:.3f} | {delta:+.3f} [{low:+.3f}, {high:+.3f}] | "
                f"{mean['brier']:.3f} | {mean['conflict']:.3f} | {mean['ready']:.3f} | "
                f"{round(mean['false_ready'] * 768)} | {mean['ms'][0]:.2f}/{mean['ms'][1]:.2f} | "
                f"{mean['passes']:.2f} | {int(mean['parameters'])} | {peak / 2**20:.1f} | {'yes' if passed else 'no'} |"
            )
    if details:
        print_details(summaries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("runs/paired"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--details",
        action="store_true",
        help="add fields and delivered coverage/error by confidence",
    )
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    if not args.report_only:
        for name, variant, extra in variants():
            module = "hybrid_policy_bench" if name.startswith("v5") else "hybrid_bench"
            print(name, file=sys.stderr, flush=True)
            with (args.folder / (name + ".jsonl")).open("w") as out:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "akasha_model." + module,
                        "--device",
                        args.device,
                        "--variant",
                        variant,
                        *extra,
                    ],
                    stdout=out,
                    check=True,
                )
    results(args.folder, details=args.details)


if __name__ == "__main__":
    main()
