from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from akasha_model.choice_order import canonicalize_choice
from akasha_model.evidence import JsonEvidence, TextEvidence, verified_evidence, verify_evidence
from akasha_model.selective_risk import (
    GateObservation,
    audit_threshold,
    fit_and_audit,
    upper_error_bound,
)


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
    assert verify_evidence("𝄞 état 😊", TextEvidence(2, 6, "état"))
    assert not verify_evidence("𝄞 état 😊", TextEvidence(3, 7, "état"))
    assert not verify_evidence("", TextEvidence(0, 0, ""))
    state = {"a/~": [{"é": False}]}
    pointer = "/a~1~0/0/é"
    assert verify_evidence(state, JsonEvidence(pointer, False))
    assert not verify_evidence(state, JsonEvidence(pointer, 0))
    assert not verify_evidence(state, JsonEvidence("/a~1~0/00/é", False))
    assert not verify_evidence(state, JsonEvidence("/a~1~0/1/é", False))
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

    from benchmark_typed_gate import LocalScorer, fixtures, views

    from akasha_model.checkpoints import ARCH_MASK
    from akasha_model.decision import make_decision_model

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
    from benchmark_typed_gate import LocalScorer
    from benchmark_typed_rerank import typed_rank

    from akasha_model.checkpoints import ARCH_BYTE_MULTITASK, ARCH_MASK
    from akasha_model.decision import make_decision_model
    from akasha_model.multitask import MultiQuestionTinyScorer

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

        def capture(rows, scorer=scorer, architecture=architecture, packed=packed):
            batch = scorer.pack(rows)[0]
            packed.append(batch["input_ids"] if architecture == ARCH_MASK else batch["noul"]["question_ids"])
            return [SimpleNamespace(probabilities={"relevance": [0.5, 0.5]})], {}

        candidate = [{"id": "long", "text": "A long passage. " * 1000}]
        for query in ("files", "tasks"):
            assert typed_rank(SimpleNamespace(run=capture), query, candidate, "noul") == [0.5]
        assert not torch.equal(*packed)


def test_cranfield_keeps_full_qrels_and_topic_ordinals(tmp_path, experiment_scripts):
    pytest.importorskip("torch")
    from benchmark_typed_rerank import ndcg
    from prepare_cranfield import prepare

    (tmp_path / "cran.all").write_text(".I 1\n.T\ncat\n.W\ncat\n.I 2\n.W\ndog\n.I 3\n.W\nbird\n")
    (tmp_path / "cran.qry").write_text(".I 4\n.W\ncat\n.I 6\n.W\ndog\n.I 7\n.W\nbird\n")
    (tmp_path / "cranqrel").write_text("1 1 4\n1 2 -1\n1 3 2\n2 2 4\n3 3 4\n")
    train, test = prepare(tmp_path, 2)
    assert len(train) == 2 and len(test) == 1
    cat = next(row for row in [*train, *test] if row["query"] == "cat")
    assert cat["id"] == "1"
    assert cat["qrels"] == {"1": 4, "2": 0, "3": 2}
    assert [candidate["id"] for candidate in cat["candidates"]] == ["1", "2"]
    assert ndcg(["1", "2"], cat["qrels"]) < 1.0
    assert ndcg(["1", "3"], cat["qrels"]) == 1.0


def test_cohort_preserves_path_a_veto_and_disjoint_groups(tmp_path, experiment_scripts):
    pytest.importorskip("torch")
    from benchmark_typed_gate import TOOLS, fixtures, load_cohort, observe

    from akasha_model.wire import tool_spec_to_dict

    path = tmp_path / "cohort.jsonl"
    rows = [{**fixtures(split, 1)[0], "split": split, "path_a_status": status,
             "catalog": {name: tool_spec_to_dict(spec) for name, spec in TOOLS.items()}}
            for split, status in (("calibration", "ready"), ("test", "blocked"))]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    calibration, test = load_cohort(path)
    probabilities = {q["id"]: ([0.9, 0.05, 0.05] if q["type"] != "noul" else [0.01, 0.99])
                     for q in rows[0]["questions"]}
    prediction = SimpleNamespace(probabilities=probabilities)
    assert observe(calibration[0], prediction).planner_ready
    assert not observe(test[0], prediction).planner_ready

    for field in ("id", "group", "lang", "workflow"):
        padded = {**rows[1], field: rows[0][field] + " "}
        path.write_text(json.dumps(rows[0]) + "\n" + json.dumps(padded), encoding="utf-8")
        with pytest.raises(ValueError, match=field):
            load_cohort(path)

    rows[1]["group"] = rows[0]["group"]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="disjoint"):
        load_cohort(path)


def test_hindsight_replay_maps_typed_responses_into_original_order(tmp_path, experiment_scripts):
    pytest.importorskip("torch")
    from benchmark_typed_gate import external_predictions, fixtures, request_packet, views
    from replay_hindsight_decisions import prediction_row

    row = views(fixtures("test", 1), "choice_order")[0]
    packet = request_packet(row, "choice_order")

    def answer(request):
        assert request["state"] == row["context"]
        assert list(request["questions"]["route"]["criteria"]) == [
            option["name"] for option in row["questions"][0]["options"]]
        assert request["questions"]["risk"]["criteria"] == ["low", "medium", "high"]
        assert "Policy and user intent" in request["questions"]["authorized"]["instructions"]
        return {"answers": {**{key: {"type": "noul", "noul": 0.8}
                              for key in tuple(request["questions"])[2:]},
            "route": {"type": "choice", "probabilities": {"records.read": 0.1,
                      "records.restore": 0.2, "records.tag": 0.7}},
            "risk": {"type": "score", "probabilities": {"2": 0.1, "0": 0.8, "1": 0.1}}}}

    reply = prediction_row(packet, answer)
    path = tmp_path / "hindsight.jsonl"
    path.write_text(json.dumps(reply), encoding="utf-8")
    predictions, timings = external_predictions(path)([row], "choice_order")
    assert predictions[0].probabilities["route"] == [0.7, 0.2, 0.1]
    assert predictions[0].probabilities["risk"] == [0.8, 0.1, 0.1]
    assert predictions[0].winners["authorized"] == 1
    assert timings["external_inference_ms"]["p95"] >= 0


def test_transfer_keeps_official_evaluation_families_out_of_training(tmp_path, experiment_scripts):
    pytest.importorskip("torch")
    from train_typed_gate_variants import official_splits

    def write_split(name, families):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps({"context": family})
                                                         for family in families), encoding="utf-8")
        (tmp_path / f"{name}.metadata.jsonl").write_text("\n".join(json.dumps({"family": family})
                                                                  for family in families), encoding="utf-8")

    write_split("train", ["a", "a", "b", "c"])
    write_split("validation", ["d"])
    write_split("test", ["e"])
    write_split("ood", ["f"])
    warmup, transfer, holdouts = official_splits(tmp_path, 1)
    assert warmup[0] != transfer[0]
    assert holdouts == {"validation": [{"context": "d"}], "test": [{"context": "e"}],
                        "ood": [{"context": "f"}]}
    write_split("ood", ["e"])
    with pytest.raises(ValueError, match="disjoint families"):
        official_splits(tmp_path, 1)
