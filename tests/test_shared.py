# ruff: noqa: E402
import pytest

torch = pytest.importorskip("torch")

from akasha_model.hybrid import tiny
from akasha_model.hybrid_bench import batch, dossier, questions
from akasha_model.robust import features
from akasha_model.shared import PreparedShared, Shared, load_shared, valid_winners


def test_full_gradients_and_no_routing_label_leak():
    cases = [dossier(3), dossier(4)]
    b = batch(cases, "cpu")
    b["features"] = torch.stack([features(c.state, bind=True) for c in cases]).repeat_interleave(
        10, 0
    )
    m = Shared(tiny())
    m.loss(b).backward()
    for module in [
        m.base.encoder,
        m.fast,
        m.transition,
        m.deep,
        m.residual.gate,
        m.generator.coarse,
    ]:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert (m.control[-1].weight.grad.abs().sum(1) > 0).all()
    m.eval()
    ref = m(b, views=2)
    for k in ("valid", "label", "target", "valid_mask"):
        del b[k]
    for x, y in zip(ref, m(b, views=2), strict=True):
        torch.testing.assert_close(x, y)


def test_soft_targets_do_not_turn_errors_into_hits():
    b = dict(target=torch.tensor([[0.1, 0.9]]), label=torch.tensor([1]))
    winners = torch.tensor([[0, 1, 0]])
    assert valid_winners(b, winners).tolist() == [[False, True, False]]
    b["valid"] = torch.tensor([[[0], [1]]])
    assert valid_winners(b, winners).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_shared_replay_and_risk(device, tmp_path):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    fields = [dict(q, id=str(i)) for i, q in enumerate(questions(dossier(0)))]
    for q in fields:
        del q["target"], q["label"]
    path = tmp_path / "shared.pt"
    torch.save(Shared(tiny()).state_dict(), path)
    m = load_shared(path, device)

    def prepare():
        return PreparedShared(
            m, fields, [list("0123")], graph=device == "cuda", canonical_choice=False
        )

    for branch in range(3):
        with torch.no_grad():
            m.control[-1].weight[:3].zero_()
            m.control[-1].bias[:3].zero_()
            m.control[-1].bias[branch] = 10
        reader = prepare()
        for case in (dossier(3), dossier(14), dossier(3)):
            b = batch([case], device, views=1)
            b["features"] = features(case.state, bind=True).to(device).expand(5, -1)
            expected, arm, risk = m(b)
            p, a, r = reader.predict(case.state)
            assert a == arm.item() == branch and r == pytest.approx(risk.item(), abs=1e-5)
            torch.testing.assert_close(p, expected.softmax(-1).cpu(), atol=1e-5, rtol=1e-5)
            assert reader.predict(case.state, max_risk=0.0)[0] is None
            scores, _, risk_logits = m.outputs(b)
            safe_p, winner, _ = reader.predict(case.state, minimize_risk=True)
            assert winner == risk_logits.argmin(-1).item()
            torch.testing.assert_close(
                safe_p, scores[:, winner].softmax(-1).cpu(), atol=1e-5, rtol=1e-5
            )
        with pytest.raises(ValueError):
            reader.predict("a", max_risk=float("nan"))


def test_literal_reader_rejects_executable_pickle(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import pickle

    from scripts.ncm_sample import primitives

    path = tmp_path / "literal.pickle"
    for obj in ([[1, 2], [3, 4]], {0: b"word", 1: b"two"}):
        path.write_bytes(pickle.dumps(obj, protocol=4))
        assert primitives(path) == obj
    path.write_bytes(pickle.dumps(str, protocol=4))
    with pytest.raises(ValueError):
        primitives(path)
