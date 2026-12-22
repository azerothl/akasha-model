import pytest

from scripts.foresight_data import forecast_at, horizons


def test_three_targets_respect_ties_missing_events_and_cutoffs():
    events = [(1, "a"), (1, "b"), (2, "c"), (3, "d"), (3, "e"), (4, "f"), (5, "g"), (6, "h")]
    rows = list(horizons(events, 6))
    assert len(rows) == 3
    assert rows[0][0][-1] == "a then b"
    assert rows[0][1] == ["c then d", "e then f", None]
    assert rows[-1][1] == ["f then g", None, None]
    assert forecast_at(events, 1, 7)[1][-1] == "g then h"
    assert forecast_at(events, 4, 6) is None


def test_autonomous_rollout_keeps_first_step_frozen_and_masks_tail():
    torch = pytest.importorskip("torch")
    from akasha_model.foresight import Rollout, rollout_loss
    from akasha_model.stream_forecast import NextContext

    model = Rollout(NextContext())
    seq = torch.randn(2, 3, 384)
    bank = torch.nn.functional.normalize(torch.randn(4, 384), dim=1)
    pred = model(seq)
    assert pred.shape == (2, 3, 384)
    torch.testing.assert_close(pred[:, 0], model.first(seq))
    torch.testing.assert_close(pred.norm(dim=2), torch.ones(2, 3))
    pred.retain_grad()
    y = torch.tensor([[0, 1, -1], [0, 2, 3]])
    loss = rollout_loss(pred, y, bank)
    loss.backward()
    assert pred.grad[0, 2].abs().sum() == 0
    assert pred.grad[1, 2].abs().sum() > 0
    assert model.step.weight_hh.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.first.parameters())
    assert rollout_loss(pred, torch.full_like(y, -1), bank).item() == 0


def test_missing_withdrawn_and_contradictory_evidence_never_flip_into_a_fact():
    torch = pytest.importorskip("torch")
    from akasha_model.foresight import resolve

    first = torch.tensor([[100.0, -100.0]]).expand(7, -1)
    last = -first
    links = torch.eye(4)[[0, 3, 1, 2, 0, 1, 0]] * 100
    present = torch.tensor([True, True, True, True, False, True, True])
    changed = torch.tensor([True, True, True, True, False, True, False])
    last[5] = first[5]
    prob, state = resolve(first, last, links, changed, present)
    assert state.argmax(1).tolist() == [0, 0, 3, 2, 1, 0, 0]
    assert prob[[0, 1, 5, 6]].argmax(1).tolist() == [1, 0, 0, 1]
    assert prob[2:5].sum() < 1e-6
    torch.testing.assert_close(state.sum(-1), torch.ones(7))


def test_preservation_keeps_wins_and_distills_only_verified_corrections():
    torch = pytest.importorskip("torch")
    from akasha_model.foresight import preserve

    anchor = torch.tensor([[3.0, 0.0], [0.0, 3.0], [0.0, 3.0]])
    teacher = anchor.flip(1)
    y = torch.tensor([0, 0, 1])
    protected = torch.tensor([[3.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
    assert preserve(protected, anchor, teacher, y) < 1e-6
    assert preserve(teacher, anchor, teacher, y) > 1
    assert preserve(anchor, anchor, teacher, y) > 0


def test_refusal_cost_backpropagates_through_confidence_and_decision():
    torch = pytest.importorskip("torch")
    from akasha_model.foresight import selective_cost

    z = torch.tensor([[3.0, 0.0], [0.0, 3.0]], requires_grad=True)
    s = torch.zeros(2, requires_grad=True)
    selective_cost(z, s, torch.zeros(2, dtype=torch.long)).backward()
    assert s.grad[0] < 0 < s.grad[1]
    assert (z.grad[:, 0] < 0).all()


def test_extra_confidence_can_be_replayed_alone_and_in_batch():
    np = pytest.importorskip("numpy")
    from akasha_model.stream_risk import Hierarchy

    rng = np.random.default_rng(42)
    conf = rng.random((30, 2))
    marg = rng.random((30, 5))
    domain = np.eye(3)[np.arange(30) % 3]
    h = Hierarchy.fit(conf, marg, domain, marg > 0.45)
    p, j = h.predict(conf, marg, domain)
    assert (j <= p.min(1)).all()
    np.testing.assert_allclose(h.predict(conf[:1], marg[:1], domain[:1])[1], j[:1])


def test_new_head_starts_from_the_anchor_and_trains_both_outputs():
    torch = pytest.importorskip("torch")
    from akasha_model.foresight import Decision, selective_cost

    net = Decision(2)
    x = torch.randn(4, 3, 384)
    anchor = torch.randn(4, 2)
    options = torch.tensor([[0] * 5, [1] * 5])
    scores, confidence = net(1, x, x[:, 0], anchor, options, True)
    torch.testing.assert_close(scores, anchor)
    loss = selective_cost(scores, confidence, torch.tensor([0, 1, 1, 0]))
    loss.backward()
    assert net.output[1].weight.grad.abs().sum() > 0
    assert net.output[0].weight.grad is None
    assert net.accept[-1].weight.grad.abs().sum() > 0
    assert net.shared[1].weight.grad.abs().sum() > 0
