from __future__ import annotations

import json

import pytest

from akasha_model import (
    ChoiceQuestion,
    DecisionRequest,
    NoulQuestion,
    OptionSpec,
    ScoreLevel,
    ScoreQuestion,
)
from akasha_model.evidence import EvidenceRule, JsonEvidence, locate_evidence
from akasha_model.offline import ModelAbsentError
from akasha_model.rerank import LocalReranker, Passage


@pytest.fixture
def byte_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from akasha_model.checkpoints import ARCH_BYTE_MULTITASK, stamp_payload
    from akasha_model.multitask import MultiQuestionTinyScorer

    torch.manual_seed(7)
    config = {"context_tokens": 128, "question_tokens": 56, "width": 16, "rank": 8,
              "encoder": "lexical", "calibration": {"noul_scale": 1.3, "noul_bias": 3.0}}
    model = MultiQuestionTinyScorer(**{key: value for key, value in config.items() if key != "calibration"})
    path = tmp_path / "multi.pt"
    torch.save(stamp_payload({"config": config, "state_dict": model.state_dict()}, ARCH_BYTE_MULTITASK), path)
    return path


@pytest.mark.parametrize("kind", ["byte", "mask"])
def test_typed_batch_preserves_order_width_and_explicit_abstention(kind, byte_checkpoint, tmp_path, capsys):
    torch = pytest.importorskip("torch")
    from akasha_model.decision import make_decision_model, save_decision_checkpoint
    from akasha_model.inference import DecisionScorer, decision_request_from_dict, main

    checkpoint = byte_checkpoint
    if kind == "mask":
        config = {"encoder": "tiny", "width": 16, "encoder_layers": 1, "head_layers": 0,
                  "max_len": 128, "head_max_len": 72, "option_max_len": 14}
        model, _ = make_decision_model(config, torch.device("cpu"))
        checkpoint = tmp_path / "mask.pt"
        save_decision_checkpoint(checkpoint, model, config)
    scorer = DecisionScorer(checkpoint, canonical_choice=True)
    payload = {"context": "Réponse test.", "questions": [
        {"id": "route", "type": "choice", "options": ["z", "a", "missing"],
         "no_candidate": "a", "insufficient_context": "missing", "instructions": "Choose a route."},
        {"id": "risk", "type": "score", "levels": ["low", "medium", "high"], "instructions": "Rate it."},
        {"id": "auth", "type": "noul", "instructions": "Is it ready?"}]}
    request = decision_request_from_dict(payload)
    second = DecisionRequest({}, (ChoiceQuestion("two", "Pick one.", (OptionSpec("b"), OptionSpec("a"))),))
    first, following = scorer.predict_many([request, second])
    assert tuple(first) == ("route", "risk", "auth")
    assert tuple(first["route"]["probabilities"]) == ("z", "a", "missing")
    assert following["two"]["probabilities"] == pytest.approx(scorer.predict(second)["two"]["probabilities"])
    assert "status" not in following["two"]
    assert first["risk"]["levels"] == ["low", "medium", "high"]
    assert sum(first["auth"]["probabilities"].values()) == pytest.approx(1.0)
    reversed_payload = {**payload, "questions": [{**payload["questions"][0],
        "options": ["missing", "a", "z"]}, *payload["questions"][1:]]}
    route = scorer.predict(decision_request_from_dict(reversed_payload))["route"]
    assert route["probabilities"] == pytest.approx(first["route"]["probabilities"])
    winner = max(route["probabilities"], key=route["probabilities"].get)
    assert route["status"] == {"a": "no_candidate", "missing": "insufficient_context", "z": "selected"}[winner]
    assert route["value"] == (winner if winner == "z" else None)
    with pytest.raises(ModelAbsentError):
        DecisionScorer(tmp_path / "missing.pt")
    path = tmp_path / "requests.jsonl"
    path.write_text(json.dumps(payload) + "\n{\n" + json.dumps(reversed_payload) + "\n", encoding="utf-8")
    assert main(["--input", str(path), "--checkpoint", str(checkpoint),
                 "--batch-size", "3", "--canonical-choice"]) == 0
    responses = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [response["line"] for response in responses] == [1, 2, 3]
    assert "error" in responses[1]
    assert responses[0]["answers"]["route"]["probabilities"] == pytest.approx(route["probabilities"])


def test_prepared_state_reuses_byte_encoding_and_invalidates_evicted_handles(byte_checkpoint):
    from akasha_model.inference import DecisionScorer

    scorer = DecisionScorer(byte_checkpoint, cache_bytes=70_000)
    state = {"request": "Read a note", "details": "Only the note is needed."}
    choice = ChoiceQuestion("route", "Pick an option.", (OptionSpec("read"), OptionSpec("list")))
    question = NoulQuestion("auth", "Is it ready?")
    score = ScoreQuestion("score", "Rate it.", (ScoreLevel("low"), ScoreLevel("high")))
    prepared = scorer.prepare_state(state)
    initial = scorer.predict(DecisionRequest(state, (choice, question)))
    reordered = scorer.predict(DecisionRequest(state, (score, question, choice)), prepared=prepared)
    for key in ("route", "auth"):
        assert reordered[key]["probabilities"] == pytest.approx(initial[key]["probabilities"], abs=1e-6)
    assert 0 < scorer.cached_tensor_bytes <= 70_000
    with pytest.raises(ValueError, match="does not match"):
        scorer.predict(DecisionRequest({**state, "new": True}, (choice,)), prepared=prepared)
    scorer.prepare_state({"request": "Different"})
    scorer.prepare_state(state)
    with pytest.raises(ValueError, match="evicted"):
        scorer.predict(DecisionRequest(state, (choice,)), prepared=prepared)
    scorer.clear_cache()
    assert scorer.cached_tensor_bytes == 0


def test_evidence_locator_keeps_offsets_repetitions_and_caller_filter(byte_checkpoint):
    from akasha_model.inference import DecisionScorer

    raw = "♫ Référence. L’accord est donné. L’accord est donné. Non, l’accord est donné."
    rule = EvidenceRule("auth", "true", sentences=("L’accord est donné.",))
    refs = locate_evidence(raw, (rule,))
    assert len(refs) == 2
    assert all(raw[item["start"]:item["end"]] == "L’accord est donné." for item in refs)
    state = {"visible": {"à/~": True}, "restricted": {"à/~": True}, "wrong": {"à/~": 1}}
    scorer = DecisionScorer(byte_checkpoint, allow_evidence=lambda ref: isinstance(ref, JsonEvidence)
                            and ref.pointer.startswith("/visible/"))
    request = DecisionRequest(state, (NoulQuestion("auth", "Is it authorized?"),),
                              (EvidenceRule("auth", "true", fields=(("à/~", True),)),))
    assert scorer.predict(request)["auth"]["evidence"] == [
        {"kind": "json_pointer", "pointer": "/visible/à~1~0", "value": True},
    ]


def test_rerank_fallback_and_stable_ties(tmp_path):
    candidates = [Passage("z", "First"), Passage("a", "Second"), Passage("b", "Third")]
    with pytest.raises(ModelAbsentError):
        LocalReranker(tmp_path)
    fallback = LocalReranker(tmp_path, fallback_to_input=True, max_candidates=3)
    assert [item.id for item in fallback.rank("query", candidates)] == ["z", "a", "b"]
    assert fallback.profile == "input_fallback"
    with pytest.raises(ValueError, match="unique"):
        fallback.rank("query", [candidates[0], candidates[0]])

    class FixedScores:
        def score(self, query, passages):
            return [.5, .5, .8]

    fallback._model = FixedScores()
    assert [item.id for item in fallback.rank("query", candidates)] == ["b", "z", "a"]


def test_capture_profile_uses_typed_names_without_touching_game_actions(tmp_path):
    torch = pytest.importorskip("torch")
    image = pytest.importorskip("PIL.Image")
    from akasha_model.captures import FORMAT, CaptureModel, CaptureScorer
    from akasha_model.vision import CHESS_OPTION_IDS, DOOM_OPTION_IDS

    model = CaptureModel()
    with torch.no_grad():
        model.sections.weight.zero_()
        model.sections.bias.copy_(torch.tensor([1., 2., 3.]))
        model.dialog.weight.zero_()
        model.dialog.bias.copy_(torch.tensor([0., 1.]))
    weights = tmp_path / "capture.pt"
    torch.save({"kind": FORMAT, "state_dict": model.state_dict()}, weights)
    png = tmp_path / "example.png"
    image.new("RGB", (64, 48)).save(png)
    scorer = CaptureScorer(weights)
    questions = (ChoiceQuestion("active_section", "Where?", (OptionSpec("settings"), OptionSpec("overview"))),
                 NoulQuestion("confirmation_dialog", "Dialog?"))
    answers = scorer.predict(png, questions)
    assert answers["active_section"]["value"] == "settings"
    assert tuple(answers["active_section"]["probabilities"]) == ("settings", "overview")
    assert answers["confirmation_dialog"]["value"] is True
    invalid = tmp_path / "invalid.gif"
    image.new("RGB", (64, 48)).save(invalid)
    with pytest.raises(ValueError, match="PNG or JPEG"):
        scorer.predict(invalid, questions)
    assert DOOM_OPTION_IDS == tuple(range(7))
    assert CHESS_OPTION_IDS == tuple(range(7, 12))
