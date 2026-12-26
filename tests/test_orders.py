import itertools

import pytest

torch = pytest.importorskip("torch")

from akasha_model.associative import EventMemory  # noqa: E402
from akasha_model.orders import Orders  # noqa: E402


def test_compressed_histories_match_all_orders():
    opts = torch.cartesian_prod(*[torch.arange(2)] * 5)
    net = Orders(opts).prepare(torch.tensor([0, 2]))
    x = torch.rand(1, 5, 5), torch.rand(1, 5, 96), torch.rand(1, 32)
    prior = torch.randn(1, len(opts))
    orders = torch.tensor(list(itertools.permutations(range(5))))
    pos = orders.repeat_interleave(len(opts), 0)
    y = opts.repeat(len(orders), 1)
    histories = net.ordered(y, pos)
    h = net.context(*x)
    logits = net.logits(h, histories).log_softmax(-1) - net.logits(h, 0).log_softmax(-1)
    scores = logits.gather(-1, y[..., None]).sum((1, 2))
    torch.testing.assert_close(net(*x, prior), prior + scores.reshape(120, -1).mean(0))
    assert net.support.sum() == 2


def test_reorder_preserves_field_identities():
    opts = torch.cartesian_prod(*[torch.arange(2)] * 5)
    net = Orders(opts).prepare(torch.tensor([1]))
    idx = torch.tensor([4, 1, 3, 0, 2])
    other = Orders(opts[:, idx])
    other.encode.load_state_dict(net.encode.state_dict())
    other.read.load_state_dict(net.read.state_dict())
    with torch.no_grad():
        other.prefix.copy_(net.prefix[idx])
    other.prepare(torch.tensor([1]))
    p, z, c, prior = (
        torch.rand(3, 5, 5),
        torch.rand(3, 5, 96),
        torch.rand(3, 32),
        torch.rand(3, len(opts)),
    )
    torch.testing.assert_close(net(p, z, c, prior), other(p[:, idx], z[:, idx], c, prior))


def test_temporal_operators():
    net = EventMemory([], 12)
    first = torch.tensor([[0.0, 20.0, 0.0, 0.0, 0.0, 0.0]]).expand(4, -1)
    last = torch.tensor([[20.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).expand(4, -1)
    pred, conflict = net.update(first, last, 20 * torch.eye(4))
    assert pred[[0, 2, 3]].argmax(1).tolist() == [0, 0, 1]
    assert (conflict > 0.5).tolist() == [False, True, False, False]
    assert not (net.update(first, first, 20 * torch.eye(4))[1] > 0.5).any()


def test_calibration_vetoes_unknown_and_conflicts():
    net = EventMemory([], 6)
    net.calibration[-1] = -100
    signals = torch.zeros(3, 6)
    signals[0, -1] = 1.0
    flags = torch.tensor([[1, 1, 0], [1, -1, 0], [1, 1, 0]])
    risk = net.calibrate(torch.zeros(3), signals, flags)
    assert (risk > 0.05).tolist() == [True, True, False]


def test_ambiguous_relation_cannot_be_overruled_by_status():
    net = EventMemory([], 6)
    with torch.no_grad():
        net.relation.weight.zero_()
        net.relation.bias.zero_()
    events = torch.zeros(3, 3, 3, 384)
    events[1, 2, 1] = 1.0
    risk = net.guarded(torch.tensor([0.01, 0.01, 1.0]), events)
    torch.testing.assert_close(risk, torch.tensor([0.01, 0.75, 1.0]))


def test_nearest_match_is_separate_for_each_status():
    net = EventMemory([], 12)
    with torch.no_grad():
        net.status.weight.zero_()
        net.status.bias.zero_()
        net.bank.copy_(torch.eye(12, 384))
    scores, sim = net.associate(torch.eye(12, 384))
    torch.testing.assert_close(scores.argmax(1), torch.arange(12) % 6)
    torch.testing.assert_close(sim, torch.ones(12))
