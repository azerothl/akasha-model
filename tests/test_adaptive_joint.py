# ruff: noqa: E402
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from akasha_model.adaptive_joint import (
    finite_cutoff,
    fit_selector,
    monotone_success,
    select,
    unfamiliarity,
)
from akasha_model.coherent import error_risk
from akasha_model.intent_joint import IntentJoint, intent_ids


def test_paired_utility_and_safe_tie():
    features = torch.tensor([[-1.0], [1.0]] * 12)
    pred = torch.stack((torch.zeros(24, 5), torch.ones(24, 5)), 1).long()
    mass = torch.ones(24, 2) * 0.3
    labels = (features > 0).expand(-1, 5)
    params = fit_selector(features, pred, labels)
    chosen, _, use = select((pred, mass, features), params)
    assert torch.equal(chosen, labels)
    assert use.sum() == 12
    tied = fit_selector(features, pred * 0, labels)
    assert not select((pred, mass, features), tied)[2].any()


def test_calibration_extremes_and_quantile():
    m = torch.tensor([0.0, 0.01, 0.5, 0.99, 1.0])
    for y in [m > 0.6, m < 0.3, torch.ones_like(m), torch.zeros_like(m)]:
        risk = error_risk(m, monotone_success(m, y))
        assert torch.isfinite(risk).all()
        assert (risk[:-1] >= risk[1:]).all()
    assert finite_cutoff(m, 0.8) == 1
    assert finite_cutoff(m, 0.5) == 0.5
    with pytest.raises(ValueError):
        finite_cutoff(torch.tensor([float("nan")]), 0.8)


def test_native_semantics_receive_gradient_from_decisions():
    net = IntentJoint()
    with torch.no_grad():
        net.net.update[-1].weight.normal_()
    ids = torch.tensor([intent_ids("retirer mon accord"), intent_ids("hello")])
    p = torch.rand(2, 5, 5).softmax(-1)
    z = torch.rand(2, 5, 96)
    c = torch.rand(2, 32)
    (delta, _), aux = net(p, z, c, ids)
    delta.square().sum().backward()
    assert aux.shape == (2, 6)
    assert net.words.weight.grad.abs().sum() > 0
    assert net.words.weight.grad[0].abs().sum() == 0
    assert unfamiliarity(ids[:1], ids) < unfamiliarity(torch.zeros_like(ids[:1]), ids)


def test_equal_schedule_and_domain_separation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from adaptive_suffix import clauses
    from adaptive_transfer import GROUPS, HELD, TRAIN, schedules

    _, mixed, blocked = schedules(17)
    assert mixed.shape == blocked.shape == (160, 100)
    assert torch.equal(mixed.flatten().bincount(), blocked.flatten().bincount())
    assert all(len(torch.unique(batch // 400)) == 4 for batch in mixed)
    assert all(len(torch.unique(batch // 400)) == 1 for batch in blocked)
    assert not {x for k in TRAIN for x, _ in GROUPS[k]} & {x for k in HELD for x, _ in GROUPS[k]}
    for text in ("merci mais non", "please stop", "t=1", "a" * 161, "no, thanks"):
        assert not clauses(text)
