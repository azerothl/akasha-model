"""Fit and audit an optional abstention threshold on separate gate cohorts."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True)
class GateObservation:
    group: str
    confidence: float
    planner_ready: bool
    expected_ready: bool

    def __post_init__(self) -> None:
        if not isinstance(self.group, str) or not self.group or self.group != self.group.strip():
            raise ValueError("group must be a nonempty identifier without surrounding whitespace")
        if (isinstance(self.confidence, bool) or not isinstance(self.confidence, Real)
                or not 0 <= self.confidence <= 1):
            raise ValueError("confidence must be a number in [0, 1]")
        if type(self.planner_ready) is not bool or type(self.expected_ready) is not bool:
            raise ValueError("planner_ready and expected_ready must be boolean")


def upper_error_bound(errors: int, total: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson binomial upper limit."""
    if not 0 < alpha < 1 or not 0 <= errors <= total:
        raise ValueError("invalid binomial counts or alpha")
    if errors == total:
        return 1.0
    if errors == 0:
        return -math.expm1(math.log(alpha) / total)
    log_comb = [math.lgamma(total+1) - math.lgamma(k+1) - math.lgamma(total-k+1)
                for k in range(errors+1)]
    low, high = errors / total, 1.0
    for _ in range(48):
        p = (low + high) / 2
        logs = [base + k * math.log(p) + (total-k) * math.log1p(-p)
                for k, base in enumerate(log_comb)]
        largest = max(logs)
        log_cdf = largest + math.log(sum(math.exp(value-largest) for value in logs))
        if log_cdf > math.log(alpha):
            low = p
        else:
            high = p
    return high


def audit_threshold(rows: Iterable[GateObservation], threshold: float | None,
                    alpha: float = 0.05) -> dict:
    """Treat a group with any incorrect accepted decision as one group error."""
    rows = tuple(rows)
    accepted = [row for row in rows if threshold is not None and row.planner_ready
                and row.confidence >= threshold]
    accepted_groups = {row.group for row in accepted}
    errors = [row for row in accepted if not row.expected_ready]
    error_groups = {row.group for row in errors}
    return {"requests": len(rows), "accepted": len(accepted), "false_ready": len(errors),
            "coverage": len(accepted) / len(rows) if rows else 0.0,
            "accepted_groups": len(accepted_groups), "error_groups": len(error_groups),
            "upper_group_error": upper_error_bound(len(error_groups), len(accepted_groups), alpha)}


@dataclass(frozen=True)
class CalibratedGate:
    """A fixed confidence cut and its calibration population. No test observations."""
    observations: tuple[GateObservation, ...]
    risk: float
    alpha: float
    threshold: float | None

    def audit(self, test: Iterable[GateObservation]) -> dict:
        test = tuple(test)
        if not test:
            raise ValueError("empty test split")
        if {r.group for r in self.observations} & {r.group for r in test}:
            raise ValueError("calibration and test contain overlapping groups")
        result = audit_threshold(test, self.threshold, self.alpha)
        return {
            "threshold": self.threshold, "risk": self.risk, "alpha": self.alpha,
            "calibration": audit_threshold(self.observations, self.threshold, self.alpha),
            "test": result,
            "passes_test_bound": self.threshold is not None and result["upper_group_error"] <= self.risk,
        }


def calibrate_gate(calibration: Iterable[GateObservation], risk: float = 0.05,
                   alpha: float = 0.05) -> CalibratedGate:
    """Select the widest eligible cut. Only the subsequent independent test is confirmatory."""
    rows = tuple(calibration)
    if not rows or not 0 < risk < 1 or not 0 < alpha < 1:
        raise ValueError("nonempty calibration and risk and alpha in (0, 1) are required")
    # Each group enters at its highest ready score, and becomes unsafe at its
    # highest erroneous ready score. Count ties together, with no row inflation.
    first, wrong = {}, {}
    for row in rows:
        if row.planner_ready:
            first[row.group] = max(first.get(row.group, 0.), row.confidence)
            if not row.expected_ready:
                wrong[row.group] = max(wrong.get(row.group, 0.), row.confidence)
    selected = None
    # Keep every possible request cutoff, including values within a repeated group.
    prior = None
    for cut in sorted({r.confidence for r in rows if r.planner_ready}):
        n = sum(score >= cut for score in first.values())
        errors = sum(score >= cut for score in wrong.values())
        if prior == (errors, n):
            continue
        prior = (errors, n)
        if errors <= risk * n and upper_error_bound(errors, n, alpha) <= risk:
            selected = cut
            break
    return CalibratedGate(rows, risk, alpha, selected)


def fit_and_audit(calibration: Iterable[GateObservation], test: Iterable[GateObservation],
                  risk: float = 0.05, alpha: float = 0.05) -> dict:
    """Select the highest-coverage eligible threshold, then audit it once on test."""
    return calibrate_gate(calibration, risk, alpha).audit(test)
