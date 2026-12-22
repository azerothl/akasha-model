import numpy as np
import pytest


def test_direct_horizons_reuse_first_and_supervise_both_tails():
    torch = pytest.importorskip("torch")
    from akasha_model.jointcast import JointCast, forecast_loss

    torch.manual_seed(7)
    model = JointCast(1)
    x = torch.randn(4, 3, 384)
    pred = model.horizons(x)
    torch.testing.assert_close(pred[:, 0], model.net.first(x))
    torch.testing.assert_close(pred.norm(dim=-1), torch.ones(4, 3))
    torch.testing.assert_close(model(x).norm(dim=-1), torch.ones(4))
    y = torch.tensor([[0, 1, 2], [0, 2, -1], [1, -1, -1], [2, 1, -2]])
    bank = torch.nn.functional.normalize(torch.randn(3, 384), dim=-1)
    forecast_loss(pred, bank, y).backward()
    assert model.tail.weight.grad.reshape(2, -1).abs().sum(1).gt(0).all()
    assert model.net.first.project[-1].weight.grad.abs().sum() > 0


def test_censored_tail_does_not_change_loss_or_gradients():
    torch = pytest.importorskip("torch")
    from akasha_model.jointcast import forecast_loss, temporal_loss

    pred = torch.randn(3, 3, 8, requires_grad=True)
    teacher = torch.randn_like(pred, requires_grad=True)
    bank = torch.randn(3, 8)
    y = torch.tensor([[0, -1, -1], [2, -1, -2], [1, -1, -1]])
    primary = forecast_loss(pred[:, :1], bank, y)
    loss = forecast_loss(pred, bank, y)
    torch.testing.assert_close(primary, loss)
    match = temporal_loss(pred, teacher, y >= 0)
    torch.testing.assert_close(match, (pred[:, 0] - teacher[:, 0]).square().sum(1).mean())
    (loss + match).backward()
    assert teacher.grad is None
    assert torch.isfinite(pred.grad).all()
    assert not pred.grad[:, 1:].any()
    assert forecast_loss(pred, bank, torch.full_like(y, -1)) == 0


def test_temporal_distillation_preserves_order_and_changes():
    torch = pytest.importorskip("torch")
    from akasha_model.jointcast import temporal_loss

    trajectory = torch.eye(3)[None]
    mask = torch.ones(1, 3, dtype=torch.bool)
    assert temporal_loss(trajectory, trajectory, mask) == 0
    assert temporal_loss(trajectory.flip(1), trajectory, mask) > 0


def test_standalone_scores_are_equivariant_to_tuple_order():
    torch = pytest.importorskip("torch")
    from akasha_model.jointcast import JointCast

    for direct in (True, False):
        model = JointCast(1, direct).eval()
        ids = torch.randint(0, 200, (4, 3, 64))
        options = torch.cartesian_prod(*[torch.arange(2)] * 5)
        bias = torch.randn(len(options))
        before = model.decide(0, ids, options, bias)
        order = torch.randperm(len(options))
        after = model.decide(0, ids, options[order], bias[order])
        torch.testing.assert_close(before[:, order], after)
        if not direct:
            torch.testing.assert_close(before, model.net(0, ids, options, bias, None, None)[0])


def test_support_decoder_rejects_mixed_paths():
    torch = pytest.importorskip("torch")
    from akasha_model.jointcast import supported_path

    logits = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [0.0, 3.0]]])
    paths = torch.tensor([[0, 0, 0], [1, 1, 1]])
    assert supported_path(logits, paths).tolist() == [[1, 1, 1]]
    with pytest.raises(ValueError):
        supported_path(logits, paths - 1)


def test_distractor_preserves_label_and_split_and_never_copies_questions():
    pytest.importorskip("torch")
    from scripts.jointcast_views import distract, variants

    rows = [
        dict(workflow="w", context={"thread": [{"text": text}]}, questions=[{"label": i}])
        for i, text in enumerate(["first", "next"])
    ]
    views = list(variants(rows, "before"))
    assert [v["questions"] for v in views] == [v["questions"] for v in rows]
    assert views[0]["context"]["thread"][-1]["text"] == "[archived] next [active] first"
    assert rows[0]["context"]["thread"][-1]["text"] == "first"
    with pytest.raises(ValueError):
        distract(rows[0], dict(rows[1], workflow="other"), "before")
    with pytest.raises(ValueError):
        list(variants(rows[:1], "shift"))


def test_tail_estimator_falls_back_without_tail_and_keeps_one_field():
    from akasha_model.jointcast_risk import TailError, top_field

    rng = np.random.default_rng(42)
    mass = rng.uniform(0.01, 0.5, 60)
    margin = rng.uniform(0.2, 0.8, (60, 5))
    domain = np.eye(4)[np.arange(60) % 4]
    correct = rng.random(margin.shape) < margin
    fit = TailError.fit(mass, margin, domain, correct)
    np.testing.assert_array_equal(fit.tail, fit.common)
    margin[:12, 0] = 0.999
    correct[:12, 0] = False
    fit = TailError.fit(mass, margin, domain, correct)
    assert not np.allclose(fit.tail, fit.common)
    p = fit.predict(mass, margin, domain)
    assert p.shape == correct.shape and np.all((0 <= p) & (p <= 1))
    np.testing.assert_array_equal(top_field(p).max(1), p.max(1))
    assert np.all((top_field(np.ones_like(p)) > 0).sum(1) == 1)


def test_qualification_requires_both_replays_and_keeps_risk_separate():
    from scripts.jointcast_report import compare

    official = [
        dict(seed=17, arm="v0", calibrated=0.04, hits=14, fields=400),
        dict(seed=17, arm="adapt_x", calibrated=0.07, hits=60, fields=700),
    ]
    first = dict(
        seed=17,
        full={"v0": [0.4, 0.7], "x": [0.5, 0.9]},
        accepted={"v0": 0, "x": 0},
        emitted={"v0": 0, "x": 6},
    )
    second = dict(first, full={"v0": [0.4, 0.7], "x": [0.5, 1.41]})
    summary = compare(official, [first], [second], seeds=(17,))
    assert not summary["x"]["within_latency"]
    assert not summary["x"]["within_brier"]
    assert not summary["x"]["joint_coverage"]
    with pytest.raises(ValueError, match="incomplete"):
        compare(official, [first], [second])
    with pytest.raises(ValueError, match="inconsistent"):
        compare(official, [first], [dict(second, accepted={"v0": 0, "x": 1})], seeds=(17,))
