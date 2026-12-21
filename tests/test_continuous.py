# ruff: noqa: E402 -- torch is optional for Path A
import pytest

torch = pytest.importorskip("torch")

from akasha_model.hybrid import Hybrid, save_hybrid, tiny
from akasha_model.hybrid_api import HybridScorer
from akasha_model.inference import decision_request_from_dict


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("variant", ["continuous", "robust", "filtered", "bound", "latent"])
def test_prepared_state_refresh_and_order(tmp_path, device, variant):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    path = tmp_path / "model.pt"
    save_hybrid(Hybrid(tiny(), variant, 4 if variant == "latent" else 1), path)
    scorer = HybridScorer(path, device)
    groups = [["route", "risk"]]

    def request(state):
        return decision_request_from_dict(
            dict(
                context=state,
                questions=[
                    dict(id="route", type="choice", instructions="pick", options=["z", "a", "b"]),
                    dict(
                        id="risk", type="score", instructions="risk", levels=["low", "mid", "high"]
                    ),
                    dict(id="ok", type="noul", instructions="ok?"),
                ],
            )
        )

    prepared = scorer.prepare(request("initial"), groups, graph=device == "cuda")
    for state in ("é" * 200, "tag=yes a", {"file": "a[MASK]b", "é": 1}, ["short"], "é" * 200):
        actual = prepared.predict(state)
        ref = scorer.predict(request(state), groups)
        for key in ref.answers:
            assert actual.answers[key]["probabilities"] == pytest.approx(
                ref.answers[key]["probabilities"], abs=1e-5
            )
        assert tuple(actual.answers["route"]["probabilities"]) == ("z", "a", "b")
    with pytest.raises(ValueError):
        scorer.prepare(request("x"), [["unknown"]])


def test_prepared_rejects_nonfinite_and_other_models(tmp_path):
    path = tmp_path / "model.pt"
    save_hybrid(Hybrid(tiny(), "v3", paths={"a": [("inspect", "read")]}), path)
    scorer = HybridScorer(path)
    with pytest.raises(ValueError):
        scorer.prepare(None)
    from akasha_model.continuous import PreparedSchema

    m = tiny().eval()
    runner = PreparedSchema(m, [dict(id="check", type="noul", instructions="ok?")])

    def inject_inf(module, inputs, out):
        out[0, 0] = -torch.inf
        return out

    hook = m.scorer.register_forward_hook(inject_inf)
    with pytest.raises(FloatingPointError):
        runner.probabilities("test")
    hook.remove()
    with torch.no_grad():
        m.scorer[-1].bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        runner.probabilities("test")


def test_raw_permutation_and_tail():
    from akasha_model.continuous import PreparedSchema
    from akasha_model.robust import consistency, features

    m = Hybrid(tiny(), "robust").eval()

    def raw(opts):
        return PreparedSchema(
            m,
            [dict(id="tool", type="choice", instructions="pick", options=opts)],
            canonical_choice=False,
        ).probabilities("file A")

    opts = ["long name", "a", "mid"]
    torch.testing.assert_close(raw(opts), raw(opts[::-1]).flip(1), atol=1e-5, rtol=0)
    assert not torch.equal(features("a " * 500 + "yes"), features("a " * 500 + "no"))
    logits = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    assert consistency(logits, dict(option_order=torch.tensor([[0, 1], [1, 0]]))) == 0
    assert consistency(logits, dict(option_order=torch.tensor([[0, 1], [0, 1]]))) > 0


def test_generation_bound_and_heldout(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.choice_trials import generate, sentences

    train = {p for h, p, _ in sentences() if not h}
    held = {p for h, p, _ in sentences() if h}
    assert len(held) == 16 and len(train) == 48 and not held & train
    vocab = ["word", "<end>"]
    assert generate(lambda _: [1, 0], vocab, "", 3) == (["word"] * 3, False)
    assert generate(lambda _: [0, 1], vocab, "") == ([], True)
