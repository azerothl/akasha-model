# ruff: noqa: E402
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from akasha_model.coherent import JointDecoder
from akasha_model.grounded import Grounded
from akasha_model.hybrid import tiny
from akasha_model.hybrid_bench import batch, dossier
from akasha_model.latent_joint import Interactions, evidence, joint, predict_tuple
from akasha_model.robust import features


def test_shared_context_equivalence_and_no_targets():
    torch.manual_seed(7)
    model = Grounded(tiny()).eval()
    cases = [dossier(3), dossier(4)]
    b = batch(cases, "cpu", views=1)
    b["features"] = torch.stack([features(c.state, bind=True) for c in cases]).repeat_interleave(
        5, 0
    )
    b["source"] = torch.randint(1, 100, (2, 128)).repeat_interleave(5, 0)
    logits, codes, ctx = model.filter(b)
    for k in ("label", "target", "valid", "valid_mask"):
        b.pop(k, None)
    p, z, c = evidence(model, b)
    torch.testing.assert_close(p, logits.softmax(-1).reshape_as(p))
    torch.testing.assert_close(z, torch.cat([v.softmax(-1) for v in codes], 1).reshape_as(z))
    torch.testing.assert_close(c, ctx[::5])


def test_residual_starts_at_joint_and_learns_from_neighbours():
    torch.manual_seed(1)
    rows = [
        dict(questions=[dict(type="noul", id=str(i), label=j, target=[1 - j, j]) for i in range(5)])
        for j in (0, 1)
    ]
    d = JointDecoder(rows, "cpu")
    p = torch.nn.functional.pad(torch.rand(3, 5, 2).softmax(-1), (0, 3))
    z = torch.rand(3, 5, 96, requires_grad=True)
    c = torch.rand(3, 32)
    net = Interactions().eval()
    correction = net(p, z, c)
    torch.testing.assert_close(
        predict_tuple(d, p, correction, 0.2, 1.0), d.decode(d.scores(p), 0.2)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    scores, _ = joint(d, p, correction[0], 0.2 + correction[1])
    scores[:, 0].sum().backward()
    opt.step()
    z.grad = None
    net(p, z, c)[0][0, 0, 0].backward()
    assert z.grad[0, 1:].abs().sum() > 0
    assert z.grad[1:].abs().sum() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_refresh_and_shape_check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from latent_latency import Replay

    with torch.inference_mode():
        b = {"x": torch.ones(2, device="cuda")}
        graph = Replay(lambda v: v["x"].square(), b)
        a = graph(b)
        b["x"].mul_(2)
        torch.testing.assert_close(graph(b), 4 * a)
        with pytest.raises(ValueError):
            graph({"x": b["x"][:1]})


def test_semantic_guard_does_not_require_download(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from latent_semantic import Semantic

    model = Semantic.__new__(Semantic)
    for s in ("No, thanks", "Merci mais non", "Please stop", "t=42", "a" * 161, "", "1.2.3.4.5"):
        assert not model.classify(s)
