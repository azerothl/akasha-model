from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from akasha_model.choice_order import canonicalize_choice
from akasha_model.evidence import JsonEvidence, TextEvidence, verified_evidence, verify_evidence
from akasha_model.selective_risk import GateObservation, audit_threshold, fit_and_audit, upper_error_bound


@pytest.fixture
def experiment_scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_choice_canonical_mapping_keeps_soft_targets_and_breaks_ties_by_name():
    original = {"type": "choice", "options": [{"name": "z", "description": "first"},
                {"name": "a", "description": "second"}, "m"], "label": 0, "target": [0.6, 0.3, 0.1]}
    sorted_question, order = canonicalize_choice(original)
    assert sorted_question["options"][0]["description"] == "second"
    assert sorted_question["label"] == 2
    assert sorted_question["target"] == [0.3, 0.1, 0.6]
    assert order.restore([0.45, 0.1, 0.45]) == ([0.45, 0.45, 0.1], 1)
    assert original["label"] == 0
    with pytest.raises(ValueError, match="align"):
        order.restore([0.45, 0.1, 0.45, 0])
    with pytest.raises(ValueError, match="unique"):
        canonicalize_choice({"type": "choice", "options": ["a", "a"]})
    with pytest.raises(ValueError, match="choice"):
        canonicalize_choice({"type": "score", "levels": ["low", "high"]})


def test_evidence_unicode_pointers_strict_types_and_missing_cases():
    assert verify_evidence("?? �tat ??", TextEvidence(2, 6, "�tat"))
    assert not verify_evidence("?? �tat ??", TextEvidence(3, 7, "�tat"))
    assert not verify_evidence("", TextEvidence(0, 0, ""))
    state = {"a/~": [{"�": False}]}
    pointer = "/a~1~0/0/�"
    assert verify_evidence(state, JsonEvidence(pointer, False))
    assert not verify_evidence(state, JsonEvidence(pointer, 0))
    assert not verify_evidence(state, JsonEvidence("/a~1~0/00/�", False))
    assert not verify_evidence(state, JsonEvidence("/a~1~0/1/�", False))
    assert not verify_evidence(state, JsonEvidence("/a~7", None))
    assert not verify_evidence(state, JsonEvidence("/missing", None))
    assert verify_evidence(state, JsonEvidence("", state))
    assert json.loads(json.dumps(verified_evidence(state, [JsonEvidence(pointer, False),
                             JsonEvidence("/missing", None)]))) == [
                                 {"kind": "json_pointer", "pointer": pointer, "value": False}]


def test_exact_bound_and_heldout_groups_prevent_optimistic_gate_results():
    assert upper_error_bound(0, 0) == 1
    assert upper_error_bound(0, 59) < 0.05 < upper_error_bound(0, 58)
    assert upper_error_bound(1, 10) == pytest.approx(0.39416, rel=1e-4)

    def cohort(prefix):
        return [GateObservation(f"{prefix}-{i}", 0.9, True, True) for i in range(60)]

    calibration = [*cohort("cal"), GateObservation("noisy", 0.6, True, False)]
    test = [*cohort("test"), GateObservation("test-0", 0.91, True, False),
            GateObservation("test-0", 0.99, False, False)]
    result = fit_and_audit(calibration, test)
    assert result["threshold"] == 0.9
    assert result["test"]["accepted"] == 61
    assert result["test"]["accepted_groups"] == 60
    assert result["test"]["error_groups"] == 1
    assert not result["passes_test_bound"]
    assert audit_threshold(test, None)["accepted"] == 0
    with pytest.raises(ValueError, match="overlapping"):
        fit_and_audit(calibration, calibration)


def test_canonical_benchmark_preserves_mixed_width_predictions_and_remaps_reordered_choice(experiment_scripts):
    torch = pytest.importorskip("torch")

    from akasha_model.checkpoints import ARCH_MASK
    from akasha_model.decision import make_decision_model
    from benchmark_typed_gate import LocalScorer, fixtures, views

    cfg = {"width": 16, "encoder_layers": 1, "head_layers": 0, "max_len": 192,
           "head_max_len": 112}
    device = torch.device("cpu")
    model, tokenizer = make_decision_model(cfg, device)
    scorer = LocalScorer(SimpleNamespace(architecture=ARCH_MASK, config=cfg, model=model,
                                       tokenizer=tokenizer), device, canonical=True)
    rows = fixtures("test", 1)
    initial = scorer.run(rows)[0]
    reversed_rows = scorer.run(views(rows, "choice_order"))[0]
    for before, after in zip(initial, reversed_rows, strict=True):
        assert before.probabilities["route"] == after.probabilities["route"][::-1]
        assert before.probabilities["risk"] == after.probabilities["risk"]
        assert len(after.probabilities["authorized"]) == 2
        assert before.winners["route"] == 2 - after.winners["route"]


def test_external_replay_aligns_predictions_without_labels_in_export(tmp_path, experiment_scripts):
    pytest.importorskip("torch")
    from benchmark_typed_gate import external_predictions, fixtures, request_packet

    row = fixtures("test", 1)[0]
    packet = request_packet(row, "original")
    assert all("label" not in question and "target" not in question for question in packet["questions"])
    probabilities = {q["id"]: [1.0, 0.0, 0.0] if q["type"] != "noul" else [0.2, 0.8]
                     for q in row["questions"]}
    path = tmp_path / "external.jsonl"
    path.write_text(json.dumps({"id": row["id"], "view": "original", "sha256": packet["sha256"],
                                "probabilities": probabilities}), encoding="utf-8")
    replay = external_predictions(path)
    outputs, durations = replay([row], "original")
    assert outputs[0].winners["authorized"] == 1
    assert durations == {}
    with pytest.raises(ValueError, match="does not match"):
        replay([{**row, "context": {"mismatch": True}}], "original")


def test_shared_state_scorer_encodes_state_once_and_isolates_questions(experiment_scripts):
    torch = pytest.importorskip("torch")

    from benchmark_typed_gate import fixtures
    from train_typed_gate_variants import SharedStateScorer, adapter

    model = SharedStateScorer()
    scorer = adapter(model, torch.device("cpu"))
    count = []
    hook = model.state_layer.register_forward_hook(lambda *_: count.append(1))
    try:
        row = fixtures("test", 1)[0]
        combined = scorer.run([row])[0][0]
        assert count == [1]
        for question in row["questions"]:
            isolated = scorer.run([{**row, "questions": [question]}])[0][0]
            qid = question["id"]
            assert isolated.probabilities[qid] == pytest.approx(combined.probabilities[qid], abs=1e-6)
    finally:
        hook.remove()


def test_pointwise_reranking_keeps_query_with_a_truncated_passage(experiment_scripts):
    torch = pytest.importorskip("torch")
    from akasha_model.checkpoints import ARCH_MASK, ARCH_BYTE_MULTITASK
    from akasha_model.decision import make_decision_model
    from akasha_model.multitask import MultiQuestionTinyScorer
    from benchmark_typed_gate import LocalScorer
    from benchmark_typed_rerank import typed_rank

    device = torch.device("cpu")
    mask_cfg = {"width": 16, "encoder_layers": 1, "head_layers": 0, "max_len": 192,
                "head_max_len": 112}
    mask, tokenizer = make_decision_model(mask_cfg, device)
    byte = MultiQuestionTinyScorer(width=16, context_tokens=128, question_tokens=96)
    models = [(ARCH_MASK, mask, tokenizer, mask_cfg), (ARCH_BYTE_MULTITASK, byte, None,
              {"context_tokens": 128, "question_tokens": 96})]
    for architecture, model, tokenizer, config in models:
        scorer = LocalScorer(SimpleNamespace(architecture=architecture, config=config, model=model,
                                           tokenizer=tokenizer), device)
        packed = []

        def capture(rows):
            batch = scorer.pack(rows)[0]
            packed.append(batch["input_ids"] if architecture == ARCH_MASK else batch["noul"]["question_ids"])
            return [SimpleNamespace(probabilities={"relevance": [0.5, 0.5]})], {}

        candidate = [{"id": "long", "text": "A long passage. " * 1000}]
        for query in ("files", "tasks"):
            assert typed_rank(SimpleNamespace(run=capture), query, candidate, "noul") == [0.5]
        assert not torch.equal(*packed)
