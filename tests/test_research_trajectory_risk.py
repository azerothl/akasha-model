from datetime import datetime, timedelta, timezone

import pytest

from akasha_model.evidence_freshness import (
    Evidence,
    Freshness,
    Invalidation,
    check_evidence,
    next_action,
)
from akasha_model.research_trajectories import (
    binary_metrics,
    calibration_report,
    fixtures,
    rankings,
    replay_scores,
)


def test_fixture_split_and_labels_are_outside_checkpoint_input():
    calibration = fixtures("calibration", 12)
    test = fixtures("test", 12)
    assert {row.trajectory for row in calibration}.isdisjoint(row.trajectory for row in test)
    assert test == fixtures("test", 12)
    assert any(row.success for row in test)
    assert any(not row.success for row in test)
    assert len({row.depth for row in test}) == 8
    for row in test:
        request = row.request()
        assert "success" not in request["context"]
        assert request["questions"][0]["label"] == 0
        assert len(request["context"]["previous_results"]) == row.depth - 1
        assert not row.success or row.permitted


def test_metrics_and_path_a_veto():
    raw = binary_metrics([0.75, 0.25], [True, False])
    assert raw["brier"] == pytest.approx(0.0625)
    assert raw["ece_10"] == pytest.approx(0.25)
    assert rankings([0.5, 0.5], [True, False]) == {"auroc": 0.5, "aupr": 0.5}
    assert rankings([1.0, 0.0], [True, False]) == {"auroc": 1.0, "aupr": 1.0}
    steps = fixtures("test", 12)
    summary = calibration_report(steps, [1.0] * len(steps))
    assert summary["all"]["coverage_risk"]["0.9"]["accepted"] == sum(s.permitted for s in steps)
    assert summary["after_failure"]["count"] == sum(bool(s.prior_failures) for s in steps)


def test_simulation_replay_is_bounded_and_deterministic():
    for row in fixtures("test", 8):
        fixed = replay_scores(row, 16, adaptive=False, seed=3)
        adaptive = replay_scores(row, 16, adaptive=True, seed=3)
        assert fixed == replay_scores(row, 16, adaptive=False, seed=3)
        assert 0 <= adaptive[2] <= fixed[2] == (16 if row.permitted else 0)
        assert all(0 <= score <= 1 for score in fixed[:2] + adaptive[:2])


@pytest.mark.parametrize("language", ["en", "fr"])
def test_expiry_invalidation_and_replay_with_trusted_clock(language):
    at = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    future = at + timedelta(minutes=5)
    entry = Evidence.from_v1({
        "schema_version": 1, "source": "store-" + language, "version": 1,
        "value": True, "observed_at": at.isoformat(), "valid_until": future.isoformat(),
    })
    invalidation = Invalidation(entry.source, 1, at + timedelta(minutes=1))
    correction = Evidence(entry.source, 2, at + timedelta(minutes=2), future, False)
    observations = [correction, entry]
    no_value = (Freshness.STALE, None)
    assert check_evidence([], [], at) == (Freshness.MISSING, None)
    assert check_evidence(observations, [invalidation], invalidation.observed_at) == no_value
    assert check_evidence(observations, [invalidation], at) == (Freshness.FRESH, True)
    assert check_evidence(observations, [invalidation], correction.observed_at) == (Freshness.FRESH, False)
    assert check_evidence(observations, [invalidation], future) == no_value
    # After observing a newer version, an older permissive one cannot revive.
    brief = Evidence(entry.source, 2, at, at + timedelta(seconds=1), False)
    assert check_evidence([entry, brief], [], at + timedelta(seconds=2)) == no_value


def test_conflicting_precondition_and_legacy_gate_status():
    at = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    future = at + timedelta(seconds=10)
    declarations = [Evidence("catalog", 1, at, future, True), Evidence("store", 1, at, future, False)]
    freshness, value = check_evidence(declarations, [], at)
    assert (freshness, value) == (Freshness.CONTRADICTORY, None)
    assert next_action("ready", freshness, value, True) == "clarify"
    assert next_action("blocked", Freshness.FRESH, True, True) == "abstain"
    assert next_action("abstain", Freshness.FRESH, True, True) == "abstain"
    assert next_action("ready", Freshness.FRESH, True, False) == "abstain"
    with pytest.raises(ValueError):
        Evidence("store", 1, at.replace(tzinfo=None), future, True)
