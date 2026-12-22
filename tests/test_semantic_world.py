import itertools

import pytest

torch = pytest.importorskip("torch")

from akasha_model.case_world import PLANS, advance  # noqa: E402
from akasha_model.coverage import field_evidence, field_risk  # noqa: E402
from akasha_model.semantic_world import SharedWorld, paired_loss, permitted, replan  # noqa: E402


def test_preconditions_match_every_simulated_transition():
    initial = list(itertools.product((0, 1), repeat=3))
    allowed = permitted(torch.tensor(initial), torch.tensor(PLANS))
    for i, flags in enumerate(initial):
        for j, (a, b) in enumerate(PLANS):
            result = advance(advance((*flags, 0, 0, 0), a), b)
            assert bool(allowed[i, j]) == (not result[4])
    scores = torch.zeros(1, 16)
    scores[:, 10] = 10
    scores[:, 15] = 1
    assert replan(scores, torch.tensor([[1, 1, 0]])).item() == 10
    for flags in ([1, 0, 0], [1, 1, 1], [-1, 1, 0]):
        assert replan(scores, torch.tensor([flags])).item() == 15


def test_joint_gradients_and_order():
    model = SharedWorld(["demo"])
    clauses = torch.randn(8, 3, 384)
    c = torch.randn(8, 32)
    h = model.state(clauses, c)
    torch.testing.assert_close(h, model.state(clauses.flip(1), c))
    model.predict(h, torch.tensor(PLANS[:8])).sum().backward()
    assert model.case.encode[1].weight.grad.abs().sum() > 0
    model.zero_grad()
    torch.nn.init.normal_(model.heads["demo"].weight)
    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    scores = model.score("demo", torch.randn(8, 5, 96), c, torch.zeros(8, 32), options)
    scores.sum().backward()
    assert model.case.encode[1].weight.grad.abs().sum() > 0
    assert paired_loss(torch.eye(4), torch.eye(4), torch.eye(4)) < paired_loss(
        torch.eye(4), torch.eye(4).flip(0), torch.eye(4)
    )


def test_field_support_does_not_depend_on_storage_order():
    sim = torch.rand(6, 24, 5)
    labels = torch.randint(2, (24, 5))
    proposal = torch.randint(2, (6, 5))
    confidence = torch.rand(6, 5, 4)
    x = field_evidence(sim, labels, proposal, confidence)
    torch.testing.assert_close(x, field_evidence(sim.flip(1), labels.flip(0), proposal, confidence))
    params = (torch.zeros(5, 7), torch.ones(5, 7), torch.ones(5, 7), torch.zeros(5))
    assert field_risk(x, params).shape == (6, 5)
