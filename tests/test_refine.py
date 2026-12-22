import pytest

torch = pytest.importorskip("torch")
from akasha_model.iterative_memory import IterativeMemory  # noqa: E402
from akasha_model.refine import HybridWorld  # noqa: E402


@pytest.mark.parametrize("quantize", [True, False])
def test_future_is_hidden_from_hybrid(quantize):
    torch.manual_seed(17)
    m = HybridWorld(quantize)
    h = torch.randn(4, 10)
    a = torch.zeros(4, 8, 3, dtype=torch.long)
    p = torch.ones(4, 4, dtype=torch.long)
    pred, policy, cost, index = m(h, a, p)
    b = a.clone()
    b[:, 4:] = 1
    other = m(h, b, p)[0]
    torch.testing.assert_close(pred[:, :3], other[:, :3])
    (pred.sum() + policy.sum() + cost).backward()
    assert m.update[0].weight.grad.abs().sum() > 0
    assert m.read[0].weight.grad.abs().sum() > 0
    if quantize:
        assert index.shape == (2, 4, 8)
        for book in m.vocab.levels:
            assert book.codes.grad.abs().sum() > 0


def test_refinement_stays_normalized_and_ignores_masked_labels():
    torch.manual_seed(17)
    m = IterativeMemory()
    torch.nn.init.normal_(m.read.weight)
    x = torch.randn(3, 24, 5)
    opts = torch.cartesian_prod(torch.arange(4), *[torch.arange(2)] * 4)
    labels = torch.nn.functional.one_hot(opts[:24], 4).float()
    lex = torch.ones(3, 64) / 64
    mask = torch.zeros(3, 24, dtype=torch.bool)
    mask[:, :4] = True
    out, marg, _ = m(x, labels, opts, lex, mask)
    torch.testing.assert_close(out.sum(1), torch.ones(3))
    assert not marg[:, 1:, 2:].any()
    labels[:4] = 0
    torch.testing.assert_close(out, m(x, labels, opts, lex, mask)[0])
    order = torch.randperm(24)
    torch.testing.assert_close(out, m(x[:, order], labels[order], opts, lex, mask[:, order])[0])
