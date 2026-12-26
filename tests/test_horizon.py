import pytest

from akasha_model.risk_bound import certificate, upper

torch = pytest.importorskip("torch")

from akasha_model.horizon import Direct  # noqa: E402
from akasha_model.primitive import PrimitiveMemory  # noqa: E402


def test_binomial_grid():
    assert upper(0, 100, 0.05) == pytest.approx(1 - 0.05**0.01)
    assert upper(1, 2, 0.05) == pytest.approx(0.95**0.5)
    assert upper(0, 0, 0.05) == 1
    assert certificate(torch.ones(10), torch.zeros(10, dtype=torch.bool), [0.5])[0] > 1
    assert certificate(torch.ones(100), torch.zeros(100, dtype=torch.bool), [0.5])[0] == 0.5


@pytest.mark.parametrize("discrete", [True, False])
def test_no_future_action_leakage(discrete):
    torch.manual_seed(17)
    m = Direct(discrete)
    h = torch.randn(4, 10)
    a = torch.zeros(4, 8, 3, dtype=torch.long)
    p = torch.ones(4, 4, dtype=torch.long)
    pred, policy, cost, _ = m(h, a, p)
    b = a.clone()
    b[:, 4:] = 1
    other = m(h, b, p)[0]
    torch.testing.assert_close(pred[:, :3], other[:, :3])
    (pred.sum() + policy.sum() + cost).backward()
    assert m.action[0].weight.grad.abs().sum() > 0
    if discrete:
        assert m.vocab.codes.grad.abs().sum() > 0


def test_masked_support_is_never_retrieved():
    model = PrimitiveMemory()
    labels = torch.zeros(17, 5, dtype=torch.long)
    labels[0] = 1
    support = torch.nn.functional.one_hot(labels, 4).float()
    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    mask = torch.arange(17)[None] == 0
    sim = torch.ones(1, 17, 5)
    sim[:, 0] = 100.0
    _, _, votes = model(sim, support, options, torch.ones(1, 32) / 32, mask)
    assert votes.argmax(-1).eq(0).all()
