"""Fit and audit an optional abstention threshold on separate gate cohorts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Iterable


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


def fit_and_audit(calibration: Iterable[GateObservation], test: Iterable[GateObservation],
                  risk: float = 0.05, alpha: float = 0.05) -> dict:
    """Select the highest-coverage eligible threshold, then audit it once on test."""
    calibration, test = tuple(calibration), tuple(test)
    if not calibration or not test or not 0 < risk < 1 or not 0 < alpha < 1:
        raise ValueError("two nonempty splits and risk and alpha in (0, 1) are required")
    if {r.group for r in calibration} & {r.group for r in test}:
        raise ValueError("calibration and test contain overlapping groups")
    thresholds = sorted({row.confidence for row in calibration if row.planner_ready})
    selected = None
    for threshold in thresholds:
        if audit_threshold(calibration, threshold, alpha)["upper_group_error"] <= risk:
            selected = threshold
            break
    result = audit_threshold(test, selected, alpha)
    return {"threshold": selected, "risk": risk, "alpha": alpha,
            "calibration": audit_threshold(calibration, selected, alpha), "test": result,
            "passes_test_bound": selected is not None and result["upper_group_error"] <= risk}
