"""Offline evidence checks for held-out gate cohorts."""

import json
import sys

import pytest

pytest.importorskip("torch")

from akasha_model.wire import tool_spec_to_dict  # noqa: E402
from scripts import benchmark_typed_gate as gate  # noqa: E402


def case(split, number, **overrides):
    row = gate.fixtures(split, 1)[0]
    key = f"{split}-{number}"
    row.update(
        split=split,
        id=key,
        group=key,
        path_a_status="ready",
        catalog={k: tool_spec_to_dict(v) for k, v in gate.TOOLS.items()},
        context={"record": key, "request": "read"},
        arguments={"record": key},
    )
    return {**row, **overrides}


def save(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("split", ["calibration", "test"])
@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("the same state", " the same state\n"),
        ({"a": 0, "b": [{"k": 1, "v": 2}]}, {"b": [{"v": 2, "k": 1}], "a": 0}),
    ],
)
def test_reassigned_context_cannot_inflate_group_counts(tmp_path, split, left, right):
    original = case(split, 0, context=left)
    duplicate = case("test", 1, context=right, expected_ready=False, lang="fr")
    rows = (case("calibration", 2), original, duplicate)
    with pytest.raises(ValueError, match="identical cohort contexts"):
        gate.load_cohort(save(tmp_path / "cohort.jsonl", *rows))


def predict(rows, view):
    predictions = []
    for row in rows:
        p = 0.75 if row["id"].endswith("-low") else 0.95
        probabilities = {
            q["id"]: [1 - p, p] if q["type"] == "noul" else [1.0, 0.0, 0.0]
            for q in row["questions"]
        }
        winners = {q["id"]: int(q["type"] == "noul") for q in row["questions"]}
        predictions.append(gate.Prediction(probabilities, winners))
    return predictions, {}


def test_frozen_threshold_preserves_host_veto_and_reports_crossed_slices(tmp_path):
    # 59 correct accepted groups clear the single one-sided bound. The additional
    # erroneous group disqualifies the lower threshold on calibration.
    calibration = [case("calibration", i) for i in range(59)]
    calibration.append(case("calibration", "low", expected_ready=False))
    first = case("test", 0, lang="fr", expected_ready=False)
    test = [
        first,
        dict(first, id="repeat"),
        case("test", "low", lang="fr"),
        case("test", 2, lang="fr", path_a_status="blocked"),
        case("test", 3, lang="fr", path_a_status="abstain"),
        case("test", 4),
        case("test", 5, workflow="other", lang="fr"),
    ]
    path = save(tmp_path / "cohort.jsonl", *calibration, *test)
    cal, held = gate.load_cohort(path)
    result = gate.evaluate_scorer(predict, cal, held, 0.05, gate.COHORT_VIEWS)
    assert result["selective_risk"]["threshold"] == 0.95
    assert not result["selective_risk"]["passes_test_bound"]
    fit = result["calibration_slices"]["by_workflow_lang"]["authorized"]["en"]
    assert fit["accepted_groups"] == 59 and fit["unfiltered"]["accepted_groups"] == 60
    for view in result["views"].values():
        assert view["by_lang"]["fr"]["requests"] == 6
        assert view["by_workflow"]["authorized"]["requests"] == 6
        cell = view["by_workflow_lang"]["authorized"]["fr"]
        assert cell["requests"] == 5 and cell["groups"] == 4
        assert cell["vetoed"] == 2 and cell["veto_bypass"] == 0
        assert cell["unfiltered"]["accepted"] == 3
        assert cell["accepted"] == cell["false_ready"] == 2
        assert cell["accepted_groups"] == cell["error_groups"] == 1
        assert cell["coverage"] == pytest.approx(0.4)


def test_veto_bypass_is_counted_even_if_threshold_rejects_all():
    rows = [case("test", 0, path_a_status="blocked")]
    unsafe = gate.GateObservation(rows[0]["group"], 0.95, True, False)
    cell = gate.slice_audits(rows, [unsafe], None)["by_lang"]["en"]
    assert cell["vetoed"] == cell["veto_bypass"] == 1
    assert cell["accepted"] == 0
    assert cell["unfiltered"]["false_ready"] == 1


def test_simulation_flag_must_be_boolean(tmp_path):
    rows = (case("calibration", 0), case("test", 0, simulated="false"))
    with pytest.raises(ValueError, match="simulated"):
        gate.load_cohort(save(tmp_path / "cohort.jsonl", *rows))


@pytest.mark.parametrize(
    ("flags", "source"),
    [
        (None, "synthetic"),
        ((False, False), "external_cohort"),
        ((True, False), "synthetic"),
        ((False, True), "synthetic"),
        ((True, True), "synthetic"),
    ],
)
def test_export_has_explicit_audit_scope(tmp_path, monkeypatch, flags, source):
    report, requests = tmp_path / "result.json", tmp_path / "requests.jsonl"
    args = [
        "benchmark_typed_gate.py",
        "--output",
        str(report),
        "--requests-out",
        str(requests),
        "--device",
        "cpu",
        "--families",
        "1",
    ]
    if flags is not None:
        path = save(
            tmp_path / "cohort.jsonl",
            case("calibration", 0, simulated=flags[0]),
            case("test", 0, simulated=flags[1]),
        )
        args.extend(["--cohort", str(path)])
    monkeypatch.setattr(sys, "argv", args)
    previous_threads = gate.torch.get_num_threads()
    try:
        gate.main()
    finally:
        gate.torch.set_num_threads(previous_threads)
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["audit_scope"]["source"] == source
    assert result["audit_scope"]["production_qualified"] is False
    assert bool(result["cohort_sha256"]) == (flags is not None)


def test_simulation_partitions_before_translations_and_vetoes():
    from collections import Counter

    from scripts.simulate_gate_cohort import episodes

    groups = {}
    counts = Counter()
    for row in episodes():
        assert row["simulated"] is True
        assert groups.setdefault(row["group"], row["split"]) == row["split"]
        counts[
            row["group"],
            row["workflow"],
            row["lang"],
            row["expected_ready"],
            row["path_a_status"] == "ready",
        ] += 1
    assert Counter(groups.values()) == {"calibration": 96, "test": 96}
    assert len(counts) == 192 * 4 * 2 * 3 and set(counts.values()) == {1}
    assert {k[-2:] for k in counts} == {(True, True), (False, True), (False, False)}


def test_grouped_search_matches_full_threshold_sweep():
    from akasha_model.selective_risk import audit_threshold, calibrate_gate

    rows = [gate.GateObservation(str(i), 0.91, True, True) for i in range(65)]
    rows += [gate.GateObservation(str(i), 0.8, True, True) for i in range(15)]
    rows += [
        gate.GateObservation("0", 0.77, True, False),
        gate.GateObservation("0", 0.98, False, False),
    ]
    for risk in (0.01, 0.05, 0.5):
        eligible = [
            t
            for t in {r.confidence for r in rows if r.planner_ready}
            if audit_threshold(rows, t)["upper_group_error"] <= risk
        ]
        frozen = calibrate_gate(reversed(rows), risk)
        assert frozen.threshold == min(eligible, default=None)
        with pytest.raises(ValueError, match="overlapping"):
            frozen.audit(rows)
