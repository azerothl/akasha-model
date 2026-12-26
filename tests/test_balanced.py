# ruff: noqa: E402
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from akasha_model.balanced import Balanced, false_ready
from akasha_model.hybrid import tiny
from akasha_model.hybrid_bench import assess, batch, dossier
from akasha_model.robust import features


def test_authorization_target_matches_gate_for_permutations():
    cases = [dossier(i) for i in range(32)]
    b = batch(cases, "cpu")
    b["veto"] = torch.tensor([c.veto for c in cases])
    scores = 6 * torch.randn(320, 3, 5, generator=torch.Generator().manual_seed(7))
    scores.masked_fill_(~b["marker_mask"][:, None].bool(), -1e9)
    bad = false_ready(scores, b, 2)
    assert 0 < bad.sum() < bad.numel()
    for i, c in enumerate(cases):
        for v in range(2):
            rows = slice(i * 10 + v, i * 10 + 10, 2)
            for a in range(3):
                x = scores[rows, a].softmax(-1)
                p = torch.zeros_like(x).scatter_add(1, b["option_order"][rows], x)
                assert assess(c, p)["false_ready"] == bad[i, v, a]


def test_balanced_gradients_and_no_teacher_at_inference():
    torch.manual_seed(7)
    cases = [dossier(i) for i in range(4)]
    b = batch(cases, "cpu")
    b["features"] = torch.stack([features(c.state, bind=True) for c in cases]).repeat_interleave(
        10, 0
    )
    b["veto"] = torch.tensor([c.veto for c in cases])
    m = Balanced(tiny(), authorization=True)
    m.loss(b).backward()
    for layer in (m.control[-1], m.extra_control):
        assert (layer.weight.grad.abs().sum(1) > 0).all()
    for module in (m.base.encoder, m.fast, m.transition, m.deep, m.residual.gate):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    m.eval()
    ref = m(b, views=2)
    for k in ("veto", "valid", "label", "target", "valid_mask"):
        del b[k]
    for x, y in zip(ref, m(b, views=2), strict=True):
        torch.testing.assert_close(x, y)
    _, _, _, risk, _, hazard = m.controls(b, 5, 2)
    torch.testing.assert_close(m.start(b, 5, 2)[-1], hazard)
    m.authorization = False
    torch.testing.assert_close(m.start(b, 5, 2)[-1], risk)


def test_same_update_budget(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from scale_warm import indices

    for size in (20000, 100000):
        idx = indices(size, 17)
        assert idx.shape == (500, 200)
        for epoch in idx.reshape(-1, size):
            assert torch.equal(epoch.sort().values, torch.arange(size))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_authorization_graph_returns_selected_hazard(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from akasha_model.hybrid_bench import questions
    from akasha_model.shared import PreparedShared

    m = Balanced(tiny(), authorization=True).eval().to(device)
    fields = [dict(q, id=str(i)) for i, q in enumerate(questions(dossier(0)))]
    for q in fields:
        del q["target"], q["label"]
    reader = PreparedShared(
        m, fields, [list("0123")], graph=device == "cuda", canonical_choice=False
    )
    for c in (dossier(3), dossier(14)):
        b = batch([c], device, views=1)
        b["features"] = features(c.state, bind=True).to(device).expand(5, -1)
        scores, arm, risk = m(b)
        p, a, r = reader.predict(c.state)
        assert a == arm.item()
        assert r == pytest.approx(risk.item(), abs=1e-5)
        torch.testing.assert_close(p, scores.softmax(-1).cpu(), atol=1e-5, rtol=1e-5)
