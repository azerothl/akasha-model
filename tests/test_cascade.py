import pytest

from scripts.cascade_data import CUTS, END, HORIZON, example


def test_forecast_window_has_no_future_or_tied_activity_as_target():
    now = CUTS[0] + 300
    events = [(now - 5 + i, str(i)) for i in range(6)] + [(now, "tie")]
    base = example(events)
    assert base[-1] == (END, END)
    assert base[-2] == "tie"
    later = example(
        events + [(now + 1, "next"), (now + HORIZON, "limit"), (now + HORIZON + 1, "beyond")]
    )
    assert base[:-1] == later[:-1]
    assert later[-1] == ("next", "limit")
    assert example(events + [(now + HORIZON + 1, "beyond")]) == base
    with pytest.raises(ValueError):
        example(events[::-1])


def test_window_excludes_cross_period_targets():
    def at(t):
        return [(t - j, "step") for j in range(5, -1, -1)]

    assert example(at(CUTS[1] - HORIZON)) is None
    assert example(at(CUTS[1]))[0] == 1
    assert example(at(CUTS[-1])) is None
    assert example(at(CUTS[1])[:-1]) is None


def test_gate_allocates_validation_budget_and_skips_negative_gains():
    np = pytest.importorskip("numpy")
    from akasha_model.cascade_gate import Gate, descriptors

    x = np.arange(100)[:, None]
    g = Gate.fit(x, np.linspace(-1.0, 1.0, 100))
    assert sum(g.use_e5(row) for row in x) == 20
    g = Gate.fit(x, -np.ones(100))
    assert not any(g.use_e5(row) for row in x)
    with pytest.raises(ValueError):
        Gate.fit(x, [1])
    assert len(descriptors(["", "é", ""], "a", ["a", "b"], False)) == 9


def test_context_student_is_order_sensitive_and_keeps_base_frozen():
    torch = pytest.importorskip("torch")
    from akasha_model.cascade import ContextStudent
    from akasha_model.history_fusion import NativeStudent

    torch.manual_seed(42)
    model = ContextStudent(NativeStudent())
    ids = torch.arange(1, 65).view(1, 64)
    reverse = ids.roll(4, 1)
    torch.testing.assert_close(model(ids), model.base(ids))
    assert not any(p.requires_grad for p in model.base.parameters())
    with torch.no_grad():
        model.delta.weight.normal_()
    assert not torch.allclose(model(ids), model(reverse))
    assert model(torch.zeros_like(ids)).isfinite().all()
    with pytest.raises(ValueError):
        model(ids[:, :15])


def test_temporal_loss_backpropagates_through_all_three_segments():
    torch = pytest.importorskip("torch")
    from akasha_model.associative import EventMemory
    from akasha_model.cascade import temporal_loss

    mem = EventMemory({}, 6).requires_grad_(False)
    x = torch.randn(4, 3, 384, requires_grad=True)
    loss = temporal_loss(mem, x, torch.tensor([[0, 1], [1, 0], [2, 2], [5, 4]]), torch.arange(4))
    loss.backward()
    assert x.grad.isfinite().all()
    assert (x.grad.abs().sum((0, 2)) > 0).all()
