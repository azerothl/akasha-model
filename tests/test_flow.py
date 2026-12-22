from itertools import product

import numpy as np
import pytest


def test_free_path_has_no_future_input_and_skips_censored_transitions():
    torch = pytest.importorskip("torch")
    from akasha_model.flow import Flow

    torch.manual_seed(1)
    net = Flow(1).eval()
    x = torch.randn(4, 3, 384)
    bank = torch.nn.functional.normalize(torch.randn(4, 384), dim=1)
    y = torch.tensor([[0, 1, 2], [1, 2, -1], [3, -2, -1], [0, -1, -1]])
    free, loss = net.train_forecast(x, bank, y)
    assert loss > 0
    loss.backward()
    assert net.transition.out.weight.grad.abs().sum() > 0
    torch.testing.assert_close(free, net.horizons(x))
    missing = torch.full_like(y, -1)
    missing[:, 0] = 0
    other, nll = net.train_forecast(x, bank, missing)
    torch.testing.assert_close(free, other)
    assert nll == 0
    torch.testing.assert_close(free.norm(dim=-1), torch.ones(4, 3))


def test_wide_beam_matches_enumeration():
    torch = pytest.importorskip("torch")
    from akasha_model.flow import Flow
    from akasha_model.jointcast import JointCast

    torch.manual_seed(2)
    net = Flow(1).eval()
    torch.nn.init.normal_(net.transition.out.weight, std=0.15)
    x = torch.randn(3, 3, 384)
    bank = torch.nn.functional.normalize(torch.randn(3, 384), dim=1)
    direct = JointCast.horizons(net, x)
    candidates = list(product(range(3), repeat=3))
    scores = []
    for path in candidates:
        total = 0
        for i, k in enumerate(path):
            h = direct[:, i]
            if i:
                h = net.transition(h, bank[path[i - 1]])
            total = total + (h @ bank.T / 0.08).log_softmax(1)[:, k]
        scores.append(total)
    best = torch.stack(scores, 1).argmax(1)
    torch.testing.assert_close(net.decode(x, bank, width=9), torch.tensor(candidates)[best])
    with pytest.raises(ValueError):
        net.decode(x, bank, width=0)


def test_memory_distinguishes_revocation_conflict_and_absence():
    torch = pytest.importorskip("torch")
    from akasha_model.flow import memory_targets

    class Memory:
        def associate(self, x):
            return 50 * x[:, :6], None

        def relation(self, x):
            return 50 * x[:, :4]

    class Head:
        def shared(self, x):
            return x

        def relation(self, x):
            return 0 * x[:, :4]

    e = torch.zeros(5, 3, 6)
    e[:, 0, 0] = 1
    e[:4, 2, 1] = 1
    e[:4, 1, :4] = torch.eye(4)
    p, _ = memory_targets(Memory(), Head(), e)
    assert p.argmax(1).tolist() == [1, 8, 7, 0, 6]
    torch.testing.assert_close(p.sum(1), torch.ones(5))


def make_ranker():
    from akasha_model.editions import EditionRanker

    rows = [{"context": {"invoice": {"number": i, "amount": i}}} for i in range(120)]
    return EditionRanker.fit(rows)


def test_source_and_relative_time_are_independent_of_order():
    rank = make_ranker()
    primary = dict(source="primary", revision=2, value={"number": 1})
    for source, revision in (("primary", 1), ("replica", 3)):
        other = dict(source=source, revision=revision, value={"number": 2})
        assert rank.choose([other, primary]) == 1
        assert rank.choose([primary, other]) == 0
    assert rank.choose([primary, dict(primary)]) is None
    assert rank.choose([primary, {}]) is None


def test_filter_keeps_novel_scalars_and_does_not_mutate_input():
    rank = make_ranker()
    row = {"context": {"invoice": {"number": 1, "novel": "keep", "snapshot": {"number": 7}}}}
    cleaned = rank.filter(row)
    assert cleaned["context"]["invoice"] == {"number": 1, "novel": "keep"}
    assert "snapshot" in row["context"]["invoice"]
    assert rank.filter(cleaned) is cleaned
    for message in ("[active] ok [legacy] no", "[legacy] no [active] ok"):
        thread = {"context": {"thread": [{"text": message}]}}
        assert rank.filter(thread)["context"]["thread"][0]["text"] == "ok"
    unknown = {"context": {"thread": [{"text": "[x] older [y] newer"}]}}
    assert rank.filter(unknown) is unknown


def test_workflow_probabilities_and_partial_policy_roundtrip():
    from akasha_model.workflow_risk import WorkflowFields, WorkflowRisk

    rng = np.random.default_rng(42)
    n = 180
    margin = rng.uniform(0.3, 0.99, (n, 5))
    domain = np.eye(4)[np.arange(n) % 4]
    y = rng.random((n, 5)) < margin
    source = (margin.prod(1), margin, domain, y)
    calibration = tuple(x[-60:] for x in source)
    model = WorkflowRisk.fit(tuple(x[:-60] for x in source), calibration)
    fields, types = model.probabilities(*calibration[:3])
    np.testing.assert_allclose(types.sum(1), 1)
    assert np.all((fields >= types[:, 0, None] - 1e-10) & (fields <= 1))
    other = WorkflowRisk(np.asarray(model.field.tolist()), np.asarray(model.joint.tolist()))
    partial = WorkflowFields(other)
    np.testing.assert_allclose(partial.predict(*calibration[:3]), fields)
    assert np.all(partial.emit(np.ones_like(fields), fields) == -1)
    with pytest.raises(ValueError):
        other.predict(calibration[0], margin[-60:, :4], calibration[2])


def test_workflow_fit_handles_empty_error_subgroups():
    from akasha_model.workflow_risk import WorkflowRisk

    x = (np.ones(8), np.ones((8, 5)), np.eye(4).repeat(2, axis=0))
    data = (*x, np.ones((8, 5), dtype=bool))
    pred = WorkflowRisk.fit(data, data).predict(*x)
    assert all(np.isfinite(v).all() for v in pred)


def test_loaded_trajectory_control_is_identical_at_initialization():
    torch = pytest.importorskip("torch")
    from akasha_model.flow import Flow
    from akasha_model.jointcast import JointCast

    torch.manual_seed(7)
    parent = JointCast(1).eval()
    x = torch.randn(4, 3, 384)
    for enabled in (False, True):
        model = Flow(1, enabled).eval()
        model.load_state_dict(parent.state_dict(), strict=not enabled)
        torch.testing.assert_close(model.horizons(x), parent.horizons(x))
        torch.testing.assert_close(model(x), parent(x))


def test_memory_gradients_stop_at_teacher():
    torch = pytest.importorskip("torch")
    from akasha_model.flow import memory_loss
    from akasha_model.foresight import Decision

    class Memory:
        def associate(self, x):
            return x[:, :6], None

        def relation(self, x):
            return x[:, :4]

    events = torch.randn(6, 3, 384, requires_grad=True)
    truth = torch.tensor([0, 2, 7, 8, 2, 3])
    kind = torch.tensor([0, 1, 2, 1, 3, 0])
    target = torch.nn.functional.one_hot(truth, 9).float().requires_grad_()
    teacher = torch.randn(6, 4, requires_grad=True)
    head = Decision(1)
    loss = memory_loss(Memory(), head, events, target, teacher, truth, kind)
    loss.backward()
    assert torch.isfinite(loss) and head.relation.weight.grad.abs().sum() > 0
    assert events.grad.abs().sum() > 0
    assert teacher.grad is None and target.grad is None


def test_source_selection_restores_only_current_observation():
    rank = make_ranker()
    base = {"number": 1, "amount": 42}
    previous = {"number": 2, "amount": 100}
    row = {
        "context": {
            "invoice": previous,
            "payment": {"hold": True},
            "revisions": [
                {"source": "primary", "revision": 10, "value": base},
                {"source": "replica", "revision": 12, "value": previous},
            ],
        }
    }
    selected = rank.filter(row)
    assert selected == {"context": {"invoice": base, "payment": {"hold": True}}}
    assert row["context"]["invoice"] == previous
    row["context"]["revisions"][1].update(source="primary", revision=10)
    assert rank.filter(row) is row
