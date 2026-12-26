import pytest

torch = pytest.importorskip("torch")

from akasha_model.case_world import PLANS  # noqa: E402
from akasha_model.compact_world import SplitWorld, grams  # noqa: E402
from akasha_model.coverage import combination_features  # noqa: E402
from akasha_model.semantic_world import permitted  # noqa: E402


def test_native_permutations_and_isolation():
    model = SplitWorld(["task"])
    model.isolate()
    ids = torch.tensor([[grams(x) for x in ("non vérifié", "bloqué", "en attente")]])
    c = torch.randn(1, 32)
    h = model.state(ids, c)
    torch.testing.assert_close(h, model.state(ids.flip(1), c))
    model.propose(h).sum().backward()
    assert model.dynamics.weight.grad is not None
    assert all(p.grad is None for p in model.case.encode.parameters())
    assert all(p.grad is None for p in model.native.parameters())
    assert model.heads["task"].weight.grad is None
    with pytest.raises(ValueError):
        grams("x" * 65)


def test_router_budget_and_mask():
    model = SplitWorld([])
    plans = torch.tensor(PLANS)
    flags = torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 1, 0], [0, 0, 1]])
    h = torch.zeros(5, 10)
    h[:, 0] = torch.tensor([10, 5, 3.5, 1, 10])
    with torch.no_grad():
        model.propose.weight.zero_()
        model.propose.bias.zero_()
        model.propose.weight[8, 0] = 1
        model.flags.weight.zero_()
        model.flags.bias.fill_(10)
    rank, k = model.route(h, flags, plans)
    assert k.tolist() == [0, 2, 4, 16, 16]
    for size in (2, 4, 16):
        out = model.simulate(h, rank, plans, size)
        assert permitted(flags, plans).gather(1, out[:, None]).all()


def test_combination_gap_with_all_marginals():
    labels = torch.tensor([[0, 1, 0, 0, 0], [1, 0, 0, 0, 0], [1, 1, 0, 0, 0]])
    fields = torch.zeros(1, 5, 4)
    proposal = torch.zeros(1, 5, dtype=torch.long)
    sim = torch.ones(1, 3, 1)
    absent = combination_features(sim, labels, fields, proposal)
    labels[2] = 0
    present = combination_features(sim, labels, fields, proposal)
    assert absent[0, 5] == 1 and present[0, 5] == 0
