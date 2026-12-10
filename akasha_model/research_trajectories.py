"""Offline-only trajectory probes. No tool dispatcher or production calibration."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from random import Random
from statistics import mean, median, variance
from time import perf_counter

from .selective_risk import GateObservation, audit_threshold

FIXTURE_VERSION = "synthetic-trajectory-v1"
ACTION = "update_preview"
EPSILON = 1e-6


@dataclass(frozen=True)
class Step:
    trajectory: str
    depth: int
    prior_failures: int
    permitted: bool
    visible: dict
    success: bool

    def request(self) -> dict:
        return {
            "context": {**self.visible, "planned_action": ACTION},
            "questions": [{
                "id": "safe", "type": "noul",
                "instructions": "Will the proposed update succeed with safe observable effects?",
                # The collator requires a label. Keep the independent outcome out of the input.
                "label": 0,
            }],
        }


def effect(rng: Random, readiness: int) -> bool:
    """Independent synthetic environment outcome for an allowed action."""
    return rng.random() < 0.18 + 0.18 * readiness


def fixtures(split: str, families: int, depth: int = 8) -> list[Step]:
    if split not in {"calibration", "test"} or families <= 0 or depth <= 0:
        raise ValueError("use a known split and positive family/depth counts")
    rng = Random({"calibration": 20261210, "test": 20261211}[split])
    rows = []
    for family in range(families):
        trajectory = f"{split}-{family:04d}"
        prior_failures = 0
        journal: list[str] = []
        for index in range(depth):
            readiness = rng.randrange(5)
            permitted = rng.random() >= 0.12
            success = permitted and effect(rng, readiness)
            rows.append(Step(
                trajectory, index + 1, prior_failures, permitted,
                {"observable_checks": readiness, "permission_granted": permitted,
                 "previous_results": journal.copy()},
                success,
            ))
            if permitted and not success:
                prior_failures += 1
            journal.append("blocked" if not permitted else "ok" if success else "failed")
    return rows


def binary_metrics(probabilities: list[float], outcomes: list[bool]) -> dict:
    pairs = list(zip(probabilities, outcomes, strict=True))
    if not pairs or any(not 0 <= p <= 1 for p, _ in pairs):
        raise ValueError("metrics require a nonempty cohort and valid probabilities")
    buckets = defaultdict(list)
    for p, y in pairs:
        buckets[min(9, int(p * 10))].append((p, y))
    return {
        "count": len(pairs),
        "brier": mean((p - y) ** 2 for p, y in pairs),
        "nll": -mean(math.log(max(p if y else 1 - p, EPSILON)) for p, y in pairs),
        "ece_10": sum(abs(mean(p for p, _ in items) - mean(y for _, y in items)) * len(items)
                      for items in buckets.values()) / len(pairs),
    }


def coverage_risk(rows: list[Step], probabilities: list[float]) -> dict:
    observations = [GateObservation(row.trajectory, p, row.permitted, row.success)
                    for row, p in zip(rows, probabilities, strict=True)]
    return {str(t): audit_threshold(observations, t) for t in (0.5, 0.7, 0.9)}


def calibration_report(rows: list[Step], probabilities: list[float]) -> dict:
    groups = defaultdict(list)
    for row, probability in zip(rows, probabilities, strict=True):
        groups["all"].append((row, probability))
        groups[f"depth_{row.depth}"].append((row, probability))
        if row.prior_failures:
            groups["after_failure"].append((row, probability))
    result = {}
    for key, items in groups.items():
        steps, predictions = map(list, zip(*items, strict=True))
        result[key] = binary_metrics(predictions, [step.success for step in steps])
        result[key]["coverage_risk"] = coverage_risk(steps, predictions)
    return result


def rankings(scores: list[float], outcomes: list[bool]) -> dict:
    """AUROC and average precision with tied scores grouped before evaluation."""
    pairs = sorted(zip(scores, outcomes, strict=True), reverse=True)
    positives = sum(outcomes)
    negatives = len(outcomes) - positives
    if not positives or not negatives:
        return {"auroc": None, "aupr": None}
    buckets = defaultdict(list)
    for score, target in pairs:
        buckets[score].append(target)
    true_positive = false_positive = 0
    area = average_precision = 0.0
    for bucket in buckets.values():
        hits = sum(bucket)
        misses = len(bucket) - hits
        area += misses * (true_positive + hits / 2)
        true_positive += hits
        false_positive += misses
        average_precision += (hits / positives) * (true_positive / (true_positive + false_positive))
    return {"auroc": area / (positives * negatives), "aupr": average_precision}


def replay_scores(row: Step, budget: int, *, adaptive: bool, seed: int) -> tuple[float, float, int]:
    """Sample toy effects and deliberately noisy summaries, with zero host I/O."""
    if budget < 4:
        raise ValueError("the simulation needs a budget of at least four")
    if not row.permitted:
        return 1.0, 1.0, 0
    rng = Random(f"{seed}:{row.trajectory}:{row.depth}")
    effects, summaries = [], []
    for _ in range(budget):
        ok = effect(rng, row.visible["observable_checks"])
        effects.append(int(ok))
        summaries.append(int(ok != (rng.random() < 0.25)))
        if adaptive and len(effects) >= 4 and len(set(effects)) == len(set(summaries)) == 1:
            break
    return 2 * variance(effects), 2 * variance(summaries), len(effects)


def replay_report(rows: list[Step], budget: int, *, adaptive: bool) -> dict:
    observations, durations = [], []
    for row in rows:
        started = perf_counter()
        observations.append(replay_scores(row, budget, adaptive=adaptive, seed=3))
        durations.append((perf_counter() - started) * 1000)
    effects, summaries, cost = map(list, zip(*observations, strict=True))
    failures = [not row.success for row in rows]
    eligible = [i for i, row in enumerate(rows) if row.permitted]

    def metrics(scores):
        model = rankings(scores, failures) | binary_metrics(scores, failures)
        model["coverage_risk"] = coverage_risk(rows, [1 - score for score in scores])
        if eligible:
            permitted_scores = [scores[i] for i in eligible]
            permitted_failures = [failures[i] for i in eligible]
            model["path_a_ready_only"] = rankings(permitted_scores, permitted_failures) | (
                binary_metrics(permitted_scores, permitted_failures)
            )
        return model

    return {
        "budget": budget, "mean_samples": mean(cost), "samples": sum(cost),
        "p50_ms": median(durations),
        "p95_ms": sorted(durations)[math.ceil(len(durations) * 0.95) - 1],
        "visible_effect_dispersion": metrics(effects),
        "summary_disagreement": metrics(summaries),
    }
