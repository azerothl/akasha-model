import pytest

from scripts.cascade_data import HORIZON, example
from scripts.stream_data import windows


def test_pretraining_consumes_equal_times_and_stops_before_boundary():
    rows = [(10, "a"), (10, "b"), (12, "c"), (14, "d"), (15, "held")]
    assert list(windows(rows, 15)) == [
        (("<start> then <start>", "<start> then <start>", "a then b"), "c then d")
    ]
    assert list(windows(rows, 14)) == []


def test_business_transfer_windows_are_disjoint():
    cuts = (0, 2 * HORIZON, 4 * HORIZON, 6 * HORIZON, 8 * HORIZON)
    seq = [(HORIZON + i, "e") for i in range(6)]
    assert example(seq, cuts) is None
    assert example([(t + HORIZON, v) for t, v in seq], cuts)[0] == 1


def test_latency_gate_honours_budget_and_restarts():
    np = pytest.importorskip("numpy")
    from akasha_model.stream_risk import TailGate, latency_cutoff

    gain = np.linspace(0, 1, 100)
    low = np.ones(100)
    high = np.full(100, 5.0)
    t = latency_cutoff(gain, low, high, 1.1)
    assert t == gain[-4]
    assert latency_cutoff(gain, low, high, 0.9) is None
    assert latency_cutoff(-gain, low, high, 2.0) is None
    g = TailGate(t)
    calls = [g.choose(1.0) for _ in range(250)]
    assert all(sum(calls[i : i + 100]) <= 4 for i in range(151))
    assert calls[100] and not calls[99]
    assert not TailGate(None).choose(1.0)


def test_hierarchy_equivalent_single_requests_and_tuple_cannot_exceed_field():
    np = pytest.importorskip("numpy")
    from akasha_model.stream_risk import Hierarchy

    rng = np.random.default_rng(42)
    marginal = rng.random((64, 5))
    marginal[:2] = [0.0, 1.0, 0.0, 1.0, 0.0]
    mass = marginal.prod(1)
    domain = np.eye(4)[np.arange(64) % 4]
    correct = rng.random((64, 5)) < marginal
    h = Hierarchy.fit(mass, marginal, domain, correct)
    p, j = h.predict(mass, marginal, domain)
    assert np.isfinite(j).all() and (j <= p.min(1)).all()
    np.testing.assert_allclose(h.predict(mass[:1], marginal[:1], domain[:1])[1], j[:1])
    with pytest.raises(ValueError):
        Hierarchy.fit(mass, marginal[:, :4], domain, correct)


def test_next_context_and_contrastive_gradient():
    torch = pytest.importorskip("torch")
    from akasha_model.stream_forecast import NextContext, paired_meanings

    model = NextContext()
    x = torch.randn(6, 3, 384, requires_grad=True)
    out = model(x)
    torch.testing.assert_close(out.norm(dim=1), torch.ones(6))
    labels = torch.tensor([1, 1, 2, 2, 3, 3])
    loss = paired_meanings(out, labels)
    loss.backward()
    assert x.grad.isfinite().all() and (x.grad.abs().sum((0, 2)) > 0).all()
    assert paired_meanings(out, torch.arange(6)).item() == 0
