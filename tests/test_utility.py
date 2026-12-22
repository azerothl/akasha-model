import pytest

torch = pytest.importorskip("torch")

from akasha_model.case_world import PLANS  # noqa: E402
from akasha_model.tuple_energy import TupleEnergy  # noqa: E402
from akasha_model.utility_world import UtilityWorld, gains  # noqa: E402


def test_energy_cache_and_prior():
    opts = torch.cartesian_prod(*[torch.arange(2)] * 5)
    net = TupleEnergy(opts)
    args = (torch.rand(3, 5, 5), torch.rand(3, 5, 96), torch.rand(3, 10), torch.randn(3, 32))
    scores = net(*args)
    scores.square().mean().backward()
    assert net.code[0].weight.grad.abs().sum() > 0
    net.freeze(torch.tensor([0, 0, 1]))
    torch.testing.assert_close(net(*args), scores)
    net.scale.zero_()
    torch.testing.assert_close(net(*args), args[-1])
    assert net.count[:3].tolist() == [2, 1, 0]


def test_risk_separates_absent_support_and_disagreement():
    opts = torch.tensor([[0] * 5, [1] * 5])
    model = TupleEnergy(opts).freeze(torch.tensor([0]))
    p = torch.zeros(2, 5, 5)
    p[:, :, 0] = 1
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    x = model.diagnostics(p, logits, logits[:1].expand_as(logits))
    torch.testing.assert_close(x[0, :2], x[1, :2])
    assert x[0, 2] > x[1, 2] and x[0, 3] < x[1, 3]
    assert x[:, 4:].tolist() == [[0, 0], [1, 1]]
    assert torch.isfinite(model.confidence(x)).all()


def test_incremental_return_uses_the_same_case():
    rewards = torch.tensor([[1.0, -1.0, 2.0], [3.0, 1.0, 0.0]])
    choices = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 0]])
    assert gains(rewards, choices).tolist() == [[-2, 1, 0], [-1, 2, 2]]


@pytest.mark.parametrize(
    "gain,budget",
    [([0.0, 0.0, 0.0], 0), ([0.1, 0.1, 0.1], 2), ([0.0, 0.1, 0.0], 4), ([0.0, 0.0, 0.1], 16)],
)
def test_net_benefit_never_overrides_host(gain, budget):
    net = UtilityWorld([])
    with torch.no_grad():
        net.value[-1].weight.zero_()
        net.value[-1].bias.copy_(torch.tensor(gain))
        net.propose.bias[8] = 100
    h = torch.zeros(1, 10)
    plans = torch.tensor(PLANS)
    rank, k = net.route(h, torch.tensor([[-1, 1, 0]]), plans)
    assert k.item() == budget
    assert not rank[0, 8].isfinite()
    out = net.simulate(h, rank, plans, budget) if budget else rank.argmax(1)
    assert plans[out, 0].item() != 2
