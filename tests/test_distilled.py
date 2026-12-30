# ruff: noqa: E402
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from akasha_model.distilled import Student
from akasha_model.hybrid import tiny
from akasha_model.hybrid_bench import batch, canonical
from akasha_model.hybrid_bench import legacy_dossier as dossier
from akasha_model.robust import features


def example(device="cpu"):
    c = dossier(3)
    b = batch([c], device, 2)
    b["features"] = features(c.state, bind=True).to(device).expand(10, -1)
    b["weight"] = 1.0
    return b


def test_single_pass_distillation():
    torch.manual_seed(17)
    m = Student(tiny(), authorization=True)
    b = example()
    m.generator.tokenizer.requires_grad_(False)
    m.generator.fit_book([b])
    codes, _, recon = m.generator.targets(b)
    assert torch.isfinite(recon).all()
    loss = m.distill(b, torch.randn_like(recon), codes)
    loss.backward()
    for module in (m.base.encoder, m.generator.detail, m.residual.gate):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    for module in (m.deep, m.transition, m.generator.tokenizer, m.control):
        assert all(p.grad is None for p in module.parameters())
    m.eval()
    expected = m(b)
    with torch.no_grad():
        for layer in (m.transition, m.fast, m.control):
            for p in layer.parameters():
                p.fill_(float("nan"))
    for key in ("target", "label", "valid", "valid_mask"):
        del b[key]
    torch.testing.assert_close(m(b), expected)


def test_balancing_keeps_each_training_row_once(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from distill_fit import balanced

    rows = [dict(workflow=j // 4, id=j) for j in range(16)]
    ordered = balanced(rows)
    assert sorted(x["id"] for x in ordered) == list(range(16))
    for i in range(0, 16, 4):
        assert len({x["workflow"] for x in ordered[i : i + 4]}) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_verified_replay_respects_menu_order_and_abstention(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from distill_audit import VerifiedFilter, schema

    m = Student(tiny(), authorization=True).eval().cuda()
    m.threshold.fill_(0.0)
    menus = schema()
    for q in menus[:2]:
        q["options"] = list(reversed(q["options"]))
    reader = VerifiedFilter(m, menus, [list("0123")])
    for c in [dossier(3), dossier(19), dossier(3)]:
        b = batch([c], "cuda", 1, canonical_choice=True)
        b["features"] = features(c.state, bind=True).cuda().expand(5, -1)
        logits, _, context = m.filter(b)
        p = canonical(logits.softmax(-1), b)
        risk = m.verify(p, context).sigmoid().item()
        assert reader.select(c.state)[0] is None
        actual, r = reader.select(c.state, max_risk=1.0)
        assert r == pytest.approx(risk, abs=1e-5)
        actual = actual.clone()
        actual[0] = actual[0].flip(0)
        actual[1, :2] = actual[1, :2].flip(0)
        torch.testing.assert_close(actual, p.cpu(), atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        reader.select(c.state, max_risk=-1)
