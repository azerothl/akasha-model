import json
from copy import deepcopy

import pytest

from scripts import stride_data
from scripts.blend_cases import CUTS, DAY, example, loan
from scripts.stride_clock import clock, collect


def test_a_fixed_landmark_does_not_require_future_events():
    start = CUTS[0] + DAY
    at = start + 2 * DAY
    first = [(start, "begin")]
    before = loan(first, at=at)
    assert before[0] == 0 and before[-1] == 0
    assert loan(first) is None and loan(first, at=start - 1) is None
    assert loan(first, at=CUTS[1] - 7 * DAY) is None
    extra = first + [
        (at + DAY, "O_SENT"),
        (at + 7 * DAY, "A_CANCELLED"),
        (at + 7 * DAY + 1, "A_DECLINED"),
    ]
    later = loan(extra, at=at)
    assert later[:2] == before[:2] and later[2] == 25
    assert clock(first, at) == clock(extra, at)
    with pytest.raises(ValueError):
        clock(first, start - 1)


def test_ties_and_disjoint_future_pair_bank():
    def case(i, end):
        t = CUTS[i] + DAY
        return [
            (t, "start"),
            (t + 2 * DAY, "x"),
            (t + 2 * DAY, "y"),
            (t + 3 * DAY, end),
            (t + 4 * DAY, "done"),
        ]

    fit, test = case(0, "training"), case(3, "hidden")
    rows = list(collect("loans", [test, fit], None))
    view, events, bank = rows[1]
    assert view == "48h" and bank == ["training then done"]
    assert [r[1] for r in events] == [0, 3]
    assert events[0][2:4] == events[1][2:4]
    # The dates differ in weekday. Vary only the future on the same day.
    other = case(0, "other")
    assert clock(fit, fit[1][0]) == clock(other, fit[1][0])
    assert events[0][2][-1] == "x then y"
    assert loan([fit[0], fit[2], fit[1], *fit[3:]], at=fit[1][0]) == loan(fit, at=fit[1][0])
    assert clock(fit, fit[1][0]) != clock(fit, fit[1][0] + 1)


def test_payment_threshold_includes_upper_endpoint_only():
    t = CUTS[0]
    events = [(t, "a", None), (t + 2 * DAY, "b", None), (t + 16 * DAY, "payment handled", None)]
    assert example(events, CUTS, at=t + 2 * DAY)[2] == 16
    assert example(events, CUTS, at=t + DAY)[2] == 1
    assert example(events, CUTS, at=t - 1) is None


def test_no_annotations_in_transferred_trace_features():
    labels = dict(
        tool_selection_correct=True,
        arguments_correct=False,
        task_completed=True,
        constraints_respected=True,
        final_answer_correct=True,
    )
    r = dict(
        task_description="check",
        user_constraints="[]",
        evaluation_labels=json.dumps(labels),
        tool_calls=json.dumps([dict(step_index=1, name="check")]),
        tool_outputs=json.dumps([dict(step_index=1, output=dict(status="error"))]),
    )
    context, y = stride_data.trace_case(r)
    other = dict(
        r, evaluation_labels=json.dumps(dict(labels, task_completed=False)), failure_category="x"
    )
    assert stride_data.trace_case(other)[0] == context and stride_data.trace_case(other)[1] != y
    assert context["trace_summary"] == dict(steps=1, tool_errors=1)
    with pytest.raises((AssertionError, ValueError)):
        stride_data.trace_case(dict(r, tool_calls="[]"))


def test_alert_excludes_responses_and_identifiers():
    r = dict(
        asset_criticality="3",
        rule_name="example",
        rule_category="test",
        severity="medium",
        source="sample",
        false_positive="False",
        escalated="True",
        time_to_assign="2",
        time_to_investigate="34",
        time_to_close="125",
    )
    c, y = stride_data.incident(r)
    other = deepcopy(r)
    other.update(
        false_positive="True",
        escalated="False",
        time_to_assign="110",
        time_to_close="10",
        analyst="x",
        alert_id="y",
        asset="hidden",
        status="complete",
    )
    assert y == (True, True, False, True, True)
    assert stride_data.incident(other)[0] == c and stride_data.incident(other)[1] != y
    masked, high = stride_data.incident(r, hide_severity=True)
    assert not high and "medium" not in masked["alert"]["evidence"]
    assert stride_data.incident(dict(other, severity="critical"), hide_severity=True) == (
        masked,
        True,
    )


def test_public_manifest_and_invalid_files(tmp_path, monkeypatch):
    monkeypatch.setattr(stride_data, "ROOT", tmp_path)
    for k, (_, rev, path, digest) in stride_data.FILES.items():
        assert len(rev) == 40 and len(digest) == 64
        (tmp_path / (k + "." + path.rsplit(".", 1)[-1])).write_bytes(b"bad")
        with pytest.raises(ValueError, match="unexpected"):
            stride_data.artifact(k)
