import pytest

torch = pytest.importorskip("torch")

from akasha_model.transition import Transition, objective, retrieve, splice  # noqa: E402


def test_future_is_causal_and_differentiable():
    torch.manual_seed(7)
    model = Transition(6)
    torch.nn.init.normal_(model.read[-1].weight)
    x = torch.randn(8, 5, 6)
    options = torch.cartesian_prod(*[torch.arange(2)] * 5)
    prior = torch.zeros(8, len(options))
    out = model(x, prior, options)
    changed = x.clone()
    changed[:, 2:] = torch.randn_like(changed[:, 2:])
    torch.testing.assert_close(out[1][:, :2], model(changed, prior, options)[1][:, :2])
    objective(out, options[:8], options).backward()
    assert model.step.weight.grad.abs().sum() > 0
    assert model.read[-1].weight.grad[-1].abs().sum() > 0


def test_recombine_blocks_without_losing_labels():
    y = torch.arange(16)[:, None].expand(-1, 5)
    x, t = splice(y[..., None].float(), y)
    assert torch.equal(t, x.squeeze(-1))
    assert torch.equal(t[:, 0], y[:, 0])
    assert torch.equal(t[:, 1], t[:, 3])
    assert torch.equal(t[:, 2], t[:, 4])


def test_select_examples_from_unordered_bank():
    scores = torch.zeros(1, 2)
    sim = torch.tensor([[[0.1], [0.9], [0.3]]])
    labels = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    weights = torch.tensor([4.0, 5.0])
    p = retrieve(scores, sim, labels, weights, 1)
    assert p[0, 1] > 0.99
    torch.testing.assert_close(p, retrieve(scores, sim.flip(1), labels.flip(0), weights, 1))
