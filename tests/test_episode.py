# ruff: noqa: E402
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from akasha_model.episode import (
    Factors,
    concept_scores,
    factor_targets,
    memory,
    similarities,
    uncertainty,
)


def test_all_tuple_codes_are_unique_and_recover_labels():
    options = torch.cartesian_prod(torch.arange(4), *[torch.arange(2)] * 4)
    codes = factor_targets(options)
    assert len(codes.unique(dim=0)) == 64
    logits = 8.0 * torch.nn.functional.one_hot(codes, 4).float()
    scores = concept_scores(logits, options)
    assert torch.equal(scores.argmax(1), torch.arange(64))
    torch.testing.assert_close(scores.exp().sum(1), torch.ones(64))


def test_prediction_chain_and_cross_domain_training():
    torch.manual_seed(0)
    m = Factors().eval()
    x = (torch.randn(6, 32), torch.randn(6, 32), torch.randn(6, 5, 96))
    y = torch.randint(2, (6, 5))
    logits, _ = m(*x)
    logits[:, 2].square().sum().backward()
    assert m.heads[0].weight.grad.abs().sum() > 0
    loss = m.loss(x, y, torch.arange(6) % 2)
    assert torch.isfinite(loss)
    torch.testing.assert_close(m(*x)[0], logits)


def test_demonstrations_use_only_paired_keys_and_labels():
    eye = torch.eye(4)
    rep = (eye, eye, eye[:, None].expand(-1, 3, -1))
    sim = similarities(rep, rep)
    w = torch.tensor([10.0, 1.0, 1.0, 1.0, 1.0, 8.0])
    scores = torch.zeros(4, 8)
    labels = torch.tensor([3, 5, 7, 0])
    p = memory(scores, sim, labels, w)
    assert torch.equal(p.argmax(1), labels)
    order = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(memory(scores, sim[:, order], labels[order], w), p)
    assert not torch.equal(memory(scores, sim, labels[order], w).argmax(1), labels)
    torch.testing.assert_close(p.sum(1), torch.ones(4))


def test_disagreement_and_no_label_leak(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from episode_audit import candidate

    p = torch.tensor([[[0.9, 0.1]], [[0.8, 0.2]], [[0.1, 0.9]]])
    assert uncertainty(p)[0, 2].item() == pytest.approx(1 / 3)
    ep = dict(
        mixed=p.log(),
        factor=p.log(),
        sim=torch.ones(3, 1, 2, 5),
        support=torch.tensor([[0, 1]] * 3),
    )
    w = torch.ones(6)
    expected = candidate(ep, 2, w)
    ep["label"] = torch.tensor([1])
    torch.testing.assert_close(expected, candidate(ep, 2, w))
    torch.testing.assert_close(candidate(ep, 0, w), p)
