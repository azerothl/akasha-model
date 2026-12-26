import pytest

torch = pytest.importorskip("torch")

from akasha_model.case_world import PLANS  # noqa: E402
from akasha_model.regret import RegretWorld, SeparateConflict  # noqa: E402
from akasha_model.semantic_world import permitted  # noqa: E402
from akasha_model.suffix import Suffix  # noqa: E402


def test_prefix_is_strictly_causal_and_cached():
    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    net = Suffix(options)
    a = options[:1].clone()
    b = a.clone()
    b[:, 2:] = 1
    assert torch.equal(net.histories(a)[:, :3], net.histories(b)[:, :3])
    net.freeze()
    torch.testing.assert_close(net.cached, net.histories(options))
    inputs = torch.rand(3, 5, 5), torch.rand(3, 5, 96), torch.rand(3, 32)
    prior = torch.randn(3, len(options))
    net.scale.zero_()
    torch.testing.assert_close(net(*inputs, prior), prior)
    net.scale.fill_(1)
    net.cached.zero_()
    torch.testing.assert_close(net(*inputs, prior), prior)


@pytest.mark.parametrize("cls", [RegretWorld, SeparateConflict])
def test_stable_memory_ignores_plastic_drift(cls):
    net = cls([])
    net.keys[:, 0] = torch.arange(1, 49)
    net.stable.normal_()
    x = net.keys[:3].clone()[None]
    c = torch.rand(1, 32)
    h, risk, known = net.read_memory(x, c)
    assert known.item() and not risk.item()
    with torch.no_grad():
        net.encoder.table.weight.normal_()
    torch.testing.assert_close(net.read_memory(x.flip(1), c)[0], h)
    x[0, 0, 1] = 1
    assert not net.read_memory(x, c)[2].item()


def test_regret_can_cancel_a_gain_and_unknown_state_abstains():
    net = RegretWorld([])
    plans = torch.tensor(PLANS)
    flags = torch.tensor([[0, 1, 1], [-1, 1, 0], [1, 1, 0]])
    h = torch.zeros(3, 10)
    with torch.no_grad():
        net.regret[-1].weight.zero_()
        net.regret[-1].bias.zero_()
        net.regret[-1].bias[0] = 1
        net.regret[-1].bias[3] = 0.8
        net.regret[-1].bias[1] = 0.3
    rank, size, risk = net.select(
        h, flags, plans, torch.tensor([1.0, 0.0, 0.0]), torch.tensor([False, False, True])
    )
    assert size.tolist() == [4, 4, 0]
    assert risk.tolist() == [1.0, 1.0, 0.5]
    for k in (2, 4, 16):
        actions = net.simulate(h, rank, plans, k)
        assert permitted(flags, plans).gather(1, actions[:, None]).all()
