# ruff: noqa: E402 -- torch is optional for Path A
import pytest

torch = pytest.importorskip("torch")

from akasha_model.hybrid import Hybrid, save_hybrid, tiny
from akasha_model.hybrid_api import HybridScorer
from akasha_model.inference import decision_request_from_dict


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_prepared_state_refresh_and_order(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    path = tmp_path / "model.pt"
    save_hybrid(Hybrid(tiny(), "continuous"), path)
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
    for state in ("é" * 200, "a", {"file": "a[MASK]b", "é": 1}, ["short"], "é" * 200):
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
