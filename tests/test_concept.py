# ruff: noqa: E402
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from akasha_model.concept import Concept
from akasha_model.hybrid import tiny
from akasha_model.hybrid_bench import batch, dossier, questions
from akasha_model.robust import features
from akasha_model.shared import PreparedShared
from akasha_model.span_codes import SpanGenerator, SpanTokenizer


def test_span_hierarchy_and_suffix_isolation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from concept_warm import spans

    ids = torch.randint(5, 128, (3, 137))
    prefix, target = spans(ids)
    assert prefix.shape == (3, 48)
    alt = ids.clone()
    alt[:, :72] = 0
    alt[:, -17:] = 0
    assert torch.equal(spans(alt)[0], prefix)
    vq = SpanTokenizer()
    loss, labels, reconstruction = vq(target)
    assert [x.size(1) for x in labels] == [1, 4, 16]
    assert reconstruction.shape == (3, 16, 261)
    loss.backward()
    assert vq.books.grad.abs().sum((1, 2)).gt(0).all()
    vq.zero_grad()
    m = SpanGenerator(tiny().encoder, vq)
    logits, decoded = m(prefix)
    assert decoded.shape == reconstruction.shape
    assert [x.size(1) for x in logits] == [1, 4, 16]
    logits[-1].square().mean().backward()
    for head in m.heads:
        assert head[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in vq.parameters())


def test_filter_reference_and_eligibility():
    m = Concept(tiny()).eval()
    b = batch([dossier(3)], "cpu", 1)
    b["features"] = features(dossier(3).state, bind=True).expand(5, -1)
    with torch.no_grad():
        for layer in (m.control[-1], m.extra_control):
            layer.weight.zero_()
            layer.bias.zero_()
        m.control[-1].bias[:3] = torch.tensor([5, 0, 3])
        assert m(b)[1].item() == 1
        m.extra_control.bias[2] = 0.2
        assert m(b)[1].item() == 2
        m.control[-1].bias[3] = -6
        assert m(b)[1].item() == 0
        m.extra_control.bias[0] = -0.5
        assert m(b)[1].item() == 2


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_concept_labels_and_replay(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    c = dossier(3)
    b = batch([c], device, 2)
    b["features"] = features(c.state, bind=True).to(device).expand(10, -1)
    b["veto"] = torch.tensor([c.veto], device=device)
    m = Concept(tiny(), authorization=True).to(device)
    m.generator.tokenizer.requires_grad_(False)
    m.loss(b).backward()
    for layer in (m.generator.coarse, m.generator.fine, m.extra_control):
        assert layer.weight.grad.abs().sum() > 0
    m.eval()
    m.calibrate(torch.full((64,), -1.0), torch.zeros(64))
    assert m.calibration.isfinite().all()
    fields = [dict(q, id=str(i)) for i, q in enumerate(questions(c))]
    for q in fields:
        del q["target"], q["label"]
    reader = PreparedShared(
        m, fields, [list("0123")], graph=device == "cuda", canonical_choice=False
    )
    b = batch([c], device, 1)
    b["features"] = features(c.state, bind=True).to(device).expand(5, -1)
    for k in ("valid", "label", "target", "valid_mask"):
        del b[k]
    scores, arm, risk = m(b)
    p, a, r = reader.predict(c.state)
    torch.testing.assert_close(p, scores.softmax(-1).cpu(), atol=1e-5, rtol=1e-5)
    assert a == arm.item() and r == pytest.approx(risk.item(), abs=1e-5)
    assert reader.predict(c.state, max_risk=0.0)[0] is None


def test_canonical_calibration_matches_prepared_inference():
    from akasha_model.balanced import false_ready
    from akasha_model.hybrid_bench import assess

    torch.manual_seed(29)
    c = dossier(131)
    fields = [dict(q, id=str(i)) for i, q in enumerate(questions(c))]
    for q in fields:
        del q["target"], q["label"]
    m = Concept(tiny(), authorization=True).eval()
    reader = PreparedShared(m, fields, [list("0123")])
    p, arm, score = reader.predict(c.state)
    b = batch([c], "cpu", 1, canonical_choice=True)
    b["veto"] = torch.tensor([c.veto])
    b["features"] = features(c.state, bind=True).expand(5, -1)
    logits, route, risk = m.outputs(b)
    assert arm == route.argmax(-1).item()
    assert score == pytest.approx(risk[0, 0, arm].sigmoid().item(), abs=1e-5)
    ordered = torch.zeros_like(p).scatter(1, b["option_order"], logits[:, arm].softmax(-1))
    torch.testing.assert_close(ordered, p, atol=1e-5, rtol=1e-5)
    assert false_ready(logits, b, 1)[0, 0, arm].item() == assess(c, p)["false_ready"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fixed_filter_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from fixed_filter import FixedFilter

    m = Concept(tiny(), authorization=True).eval().cuda()
    fields = [dict(q, id=str(i)) for i, q in enumerate(questions(dossier(3)))]
    for q in fields:
        del q["target"], q["label"]
    reader = FixedFilter(m, fields, [list("0123")])
    for c in [dossier(3), dossier(11), dossier(3)]:
        b = batch([c], "cuda", 1, canonical_choice=True)
        b["features"] = features(c.state, bind=True).cuda().expand(5, -1)
        logits, _, risk = m.outputs(b)
        expected = torch.zeros_like(logits[:, 1]).scatter(
            1, b["option_order"], logits[:, 1].softmax(-1)
        )
        p, a, r = reader.predict(c.state)
        assert a == 1 and r == pytest.approx(risk[0, 0, 1].sigmoid().item(), abs=1e-5)
        torch.testing.assert_close(p, expected.cpu(), atol=1e-5, rtol=1e-5)
