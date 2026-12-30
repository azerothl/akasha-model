"""V5 distinguishes diagnostic proposals from answers left after abstention."""

# ruff: noqa: E402 -- Path A does not require torch
import pytest

torch = pytest.importorskip("torch")
from akasha_model import hybrid_policy_bench as bench
from akasha_model.hybrid_adaptive import Policy
from akasha_model.hybrid_bench import Case


def test_withheld_views_receive_no_credit_and_no_risk_weight(monkeypatch):
    correct = (2, 0, 0, 1, 1)
    cases = [Case(k, "draft A access=yes urgent=1", (correct,), False) for k in (0, 1)]
    b = bench.requests(cases, "cpu")
    # One correct and one incorrect view per pair of accepted/withheld answers.
    p = torch.nn.functional.one_hot(torch.tensor([correct] * 4), 5).float()
    p[2, 4, :2] = torch.tensor([0.6, 0.4])  # delivered, wrong urgency
    p[3, 1, :2] = torch.tensor([0.0, 1.0])  # withheld, wrong file
    logits = p.flatten(0, 1).gather(1, b["option_order"]).clamp_min(1e-10).log()

    def replay(*args, **kwargs):
        return logits, torch.ones(4), torch.tensor([False, True, False, True])

    monkeypatch.setattr(bench, "run", replay)
    report, hits = bench.audit(None, cases, b, None, None, torch.ones(3))
    assert hits.tolist() == [0.5, 0.0]
    assert report["raw_exact"] == 0.5 and report["exact"] == 0.25
    assert report["fields"] == [1, 0.75, 1, 1, 0.75]
    assert report["delivered_fields"] == [0.5, 0.5, 0.5, 0.5, 0.25]
    assert report["risk"][0] == [1, 0.5]
    assert report["delivered_risk"][0] == [0.5, 0.5]
    assert report["delivered_risk"][0.7] == [0.25, 0]
    assert report["ready"] == 0.5 and report["false_ready"] == 0


def test_zero_budget_diagnostic_pass_never_counts_as_delivery():
    cases = [Case(1, "draft A access=yes urgent=1", ((2, 0, 0, 1, 1),), False)]
    model = bench.Hybrid(bench.tiny(), "v2", 2).eval()
    report, hits = bench.audit(
        model,
        cases,
        bench.requests(cases, "cpu"),
        Policy("margin", 1, milliseconds=0),
        torch.ones(2, 3),
        torch.ones(3),
    )
    assert report["passes"] == report["coverage"] == report["ready"] == 0
    assert report["risk"][0][0] == 1
    assert report["delivered_fields"] == [0] * 5 and hits.tolist() == [0]
    assert all(value == [0, None] for value in report["delivered_risk"].values())


def test_incomplete_calibration_fails_before_fit():
    with pytest.raises(ValueError, match="24, 24 and 16"):
        bench.calibrate(None, [None] * 63, "cpu")
