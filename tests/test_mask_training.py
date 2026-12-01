import json

import numpy as np
import pytest
import torch

from akasha_model.decision import (
    ByteTokenizer, MaskCollator, collate_items, decision_logits, load_decision_checkpoint,
    make_decision_model, save_decision_checkpoint,
)
from akasha_model.mask_calibrate import _fit_temperature, load_disjoint_splits
from akasha_model.rewards import proper_reward
from akasha_model.rlcd import grpo_loss
from akasha_model.sequence import QTYPES


SCORE = {"id": "s", "type": "score", "instructions": "Rate it.",
         "levels": ["low", "middle", "high"], "label": 0, "target": [0.8, 0.1, 0.1]}
CHOICE = {"id": "c", "type": "choice", "instructions": "Choose.",
          "options": ["one", "two"], "label": 0}
NOUL = {"id": "n", "type": "noul", "instructions": "Allowed?", "label": 0}
CPU = torch.device("cpu")
CONFIG = {"width": 16, "encoder_layers": 1, "head_layers": 1,
          "max_len": 128, "dropout": 0.0}


def test_score_grpo_uses_canonical_ordinals_in_permutation_groups():
    collator = MaskCollator(ByteTokenizer(), 128, 80)
    order = [0, 2, 1]
    batch = collate_items([collator.encode_question("state", SCORE),
                           collator.encode_question("state", SCORE, order),
                           collator.encode_question("state", CHOICE),
                           collator.encode_question("state", CHOICE, [1, 0])], 0)
    batch["group_size"] = torch.tensor(2)
    logits = torch.tensor([[0.2, 0.7, 0.1], [0.2, 0.1, 0.7],
                           [0.6, 0.4, 0.1], [0.4, 0.6, 0.1]]).log()
    legacy = {key: value for key, value in batch.items() if key != "option_order"}
    old_loss = grpo_loss(logits, legacy, 0.5, 1.0, 1.0)["supervised"]
    fixed_loss = grpo_loss(logits, batch, 0.5, 1.0, 1.0)["supervised"]
    assert abs(old_loss - fixed_loss) > 1e-3
    torch.testing.assert_close(grpo_loss(logits, batch, 0.5, 1.0, 1.0)["policy"], torch.tensor(0.0))
    mask = torch.ones(1, 3, dtype=torch.bool)
    kind = torch.tensor([QTYPES["score"]])
    target = torch.tensor([[1., 0., 0.]])
    close = proper_reward(torch.tensor([[0.2, 0.7, 0.1]]), target, kind, mask)
    far = proper_reward(torch.tensor([[0.2, 0.1, 0.7]]), target, kind, mask)
    assert close > far


def test_mask_temperature_eval_resume_and_legacy_roundtrip(tmp_path):
    model, tokenizer = make_decision_model(CONFIG, CPU)
    collator = MaskCollator(tokenizer, 128, 80)
    batch = collate_items([collator.encode_question("state", item)
                           for item in (CHOICE, SCORE, NOUL)], 0)
    with torch.no_grad():
        raw = decision_logits(model.eval(), batch)
        torch.manual_seed(4)
        raw_training = decision_logits(model.train(), batch)
        model.set_temperature([0.6, 1.5, 2.0])
        model.eval()
        scaled = decision_logits(model, batch)
        valid = batch["marker_mask"]
        torch.testing.assert_close(scaled[valid], (raw / model.temperature[:, None])[valid])
        assert torch.equal(raw.argmax(-1), scaled.argmax(-1))
        torch.manual_seed(4)
        torch.testing.assert_close(decision_logits(model.train(), batch), raw_training)
    path = tmp_path / "model.pt"
    save_decision_checkpoint(path, model, CONFIG)
    restored, _, config = load_decision_checkpoint(path, CPU)
    torch.testing.assert_close(restored.temperature, model.temperature)
    assert config["temperature"] == restored.temperature.tolist()
    payload = torch.load(path, weights_only=False)
    payload["config"].pop("temperature")
    payload["state_dict"].pop("temperature")
    torch.save(payload, path)
    restored, _, _ = load_decision_checkpoint(path, CPU)
    torch.testing.assert_close(restored.temperature, torch.ones(3))
    with pytest.raises(ValueError, match="positive"):
        make_decision_model({**CONFIG, "temperature": [1, 0, 1]}, CPU)


def test_temperature_fit_and_calibration_overlap(tmp_path):
    logits = np.array([[4., 0., -1e4]] * 4)
    targets = np.array([[1., 0., 0.]] * 3 + [[0., 1., 0.]])
    mask = np.array([[True, True, False]] * 4)
    assert _fit_temperature(logits, targets, mask) == pytest.approx(4 / np.log(3))
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for path, state in ((first, {"a": 1, "b": 2}), (second, {"b": 2, "a": 1})):
        path.write_text(json.dumps({"context": state, "questions": [SCORE]}), encoding="utf-8")
    with pytest.raises(ValueError, match="calibration overlaps train"):
        load_disjoint_splits({"train": first, "calibration": second})


@pytest.mark.parametrize("layout", ["state_first", "schema_first"])
def test_span_pooling_matches_explicit_mean_and_detects_lost_options(layout):
    model, tokenizer = make_decision_model({**CONFIG, "head_layers": 0,
                                            "option_pooling": "marker_span_mean"}, CPU)
    collator = MaskCollator(tokenizer, 80, 48, 6, layout=layout)
    item = collator.encode_question("x" * 100, SCORE, [2, 0, 1])
    assert item["token_budget"][0] > item["token_budget"][1]
    assert item["token_budget"][2] > item["token_budget"][3]
    for marker, end in zip(item["markers"], item["option_ends"]):
        assert item["ids"][marker] == tokenizer.mask_token_id
        assert tokenizer.sep_token_id not in item["ids"][marker:end]
    batch = collate_items([item, collator.encode_question("text", NOUL)], 0)
    model.eval()
    with torch.no_grad():
        logits = decision_logits(model, batch)
        hidden = model.encoder(batch["input_ids"], batch["attention_mask"]).last_hidden_state
        hidden += model.type_embedding(batch["qtype"])[:, None, :]
        pooled = torch.stack([hidden[0, start:end].mean(0)
                              for start, end in zip(item["markers"], item["option_ends"])])
        torch.testing.assert_close(logits[0], model.scorer(pooled).squeeze(-1))
        assert logits[1, 2] == -1e4
    with pytest.raises(ValueError, match="retained.*options"):
        MaskCollator(tokenizer, 16, 48, 6, layout=layout).encode_question("x", SCORE)


def test_mask_activation_checkpointing_preserves_gradients():
    model, tokenizer = make_decision_model({**CONFIG, "dropout": 0.1}, CPU)
    collator = MaskCollator(tokenizer, 100, 64)
    batch = collate_items([collator.encode_question("a", SCORE),
                           collator.encode_question("b", CHOICE)], 0)
    batch["group_size"] = torch.tensor(1)

    def gradients():
        torch.manual_seed(99)
        model.zero_grad(set_to_none=True)
        loss = grpo_loss(decision_logits(model, batch), batch, 0.5, 1.0, 1.0)["total"]
        loss.backward()
        return [param.grad.clone() for param in model.parameters()]

    expected = gradients()
    model.enable_activation_checkpointing()
    torch.testing.assert_close(gradients(), expected)
