# ruff: noqa: E402 -- skip torch imports on Path A
import pytest

torch = pytest.importorskip("torch")
from akasha_model.hybrid import Hybrid, save_hybrid
from akasha_model.hybrid_adaptive import Policy
from akasha_model.hybrid_api import HybridScorer
from akasha_model.hybrid_bench import PATHS, tiny
from akasha_model.inference import decision_request_from_dict


@pytest.mark.parametrize("variant", ["v1", "v2", "v3", "v4"])
def test_typed_api(variant, tmp_path):
    path = tmp_path / "model.pt"
    save_hybrid(Hybrid(tiny(), variant, 2 if variant == "v2" else 1, PATHS), path)
    scorer = HybridScorer(path)

    def request(options):
        return decision_request_from_dict(
            {
                "context": "file",
                "questions": [
                    dict(id="tool", type="choice", instructions="pick", options=options),
                    dict(id="risk", type="score", instructions="rate", levels=["low", "high"]),
                    dict(id="ok", type="noul", instructions="ok?"),
                ],
            }
        )

    a = request(["send", "read", "new"])
    b = request(["new", "read", "send"])
    x, y = scorer.predict_many([a, b], groups=[["tool", "risk"]])
    assert x.answers["tool"]["probabilities"] == pytest.approx(y.answers["tool"]["probabilities"])
    assert x.answers["risk"]["levels"] == ["low", "high"]
    assert isinstance(x.answers["ok"]["value"], bool)
    if variant in ("v2", "v4"):
        out = scorer.predict(
            a,
            policy=Policy("margin", 0, milliseconds=0),
            temperatures=torch.ones(2, 3),
            post=torch.ones(3),
            conflicts=lambda p: torch.zeros(1),
        )
        assert out.abstained and not out.answers
