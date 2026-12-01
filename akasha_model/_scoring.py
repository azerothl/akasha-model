"""Checkpoint-specific packing and probability decoding for typed decisions."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import torch

from .checkpoints import ARCH_BYTE_MULTITASK, ARCH_MASK
from .choice_order import canonicalize_choice
from .decision import MaskCollator
from .multitask import MultiQuestionCollator, apply_multitask_calibration, validate_multi
from .multitask_train import move as move_byte
from .rlcd import move, reported_distribution


@dataclass
class Prediction:
    probabilities: dict[str, list[float]]
    winners: dict[str, int]


class LocalScorer:
    def __init__(self, loaded, device, canonical: bool = False):
        self.loaded = loaded
        self.model = loaded.model.eval()
        self.device = device
        self.canonical = canonical
        cfg = loaded.config
        if loaded.architecture == ARCH_MASK:
            layout = cfg.get("mask_layout", "schema_first")
            self.collator = MaskCollator(
                loaded.tokenizer, cfg.get("max_len", 768), cfg.get("head_max_len", 384),
                cfg.get("option_max_len", 48), layout="schema_first" if layout == "mix" else layout,
                mix_compact_state=cfg.get("mix_compact_state", False),
            )
        elif loaded.architecture == ARCH_BYTE_MULTITASK:
            self.collator = MultiQuestionCollator(
                cfg["context_tokens"], cfg["question_tokens"], cfg.get("option_tokens", 384),
                cfg.get("max_score_levels", 10),
            )
        else:
            raise ValueError(f"unsupported typed decision architecture {loaded.architecture}")

    def pack(self, rows, *, questions_only=False):
        examples, orders = [], []
        for row in rows:
            questions, order = [], {}
            for question in row["questions"]:
                if self.canonical and question["type"] == "choice":
                    question, mapping = canonicalize_choice(question)
                    order[question["id"]] = mapping
                questions.append(question)
            examples.append(validate_multi({"context": row["context"], "questions": questions}))
            orders.append(order)
        batch = self.collator.collate_questions(examples) if questions_only else self.collator(examples)
        return batch, examples, orders

    @torch.inference_mode()
    def encode_state(self, state):
        states = self.collator.collate_states([state])
        states = self.to_device({"states": states})["states"]
        return self.model.encode_states(states, choice=True)

    def to_device(self, batch):
        return (move if self.loaded.architecture == ARCH_MASK else move_byte)(batch, self.device)

    def forward(self, batch, *, encoded=None):
        if encoded is not None:
            return self.model.forward_encoded(batch, encoded)
        if self.loaded.architecture == ARCH_MASK:
            inputs = (batch["input_ids"], batch["attention_mask"], batch["marker_pos"],
                      batch["marker_mask"], batch["qtype"])
            if getattr(self.model, "option_pooling", "marker") == "marker_span_mean":
                return self.model(*inputs, option_ends=batch["option_ends"])
            return self.model(*inputs)
        return self.model(batch)

    def unpack(self, output, batch, examples, orders):
        if self.loaded.architecture == ARCH_MASK:
            flat = reported_distribution(output, batch["marker_mask"]).cpu().tolist()
            distributions = {"mask": iter(flat)}
        else:
            calibration = self.loaded.extra.get("calibration", self.loaded.config.get("calibration"))
            output = apply_multitask_calibration(output, calibration)
            distributions = {}
            for kind, logits in output.items():
                if kind == "noul":
                    probability = logits.sigmoid()
                    values = torch.stack((1 - probability, probability), -1)
                else:
                    mask = batch[kind]["option_mask" if kind == "choice" else "level_mask"]
                    values = reported_distribution(logits, mask)
                distributions[kind] = iter(values.cpu().tolist())
        results = []
        for example, mapping in zip(examples, orders, strict=True):
            probabilities, winners = {}, {}
            for question in example.questions:
                qid, kind = question["id"], question["type"]
                values = next(distributions["mask" if self.loaded.architecture == ARCH_MASK else kind])
                count = len(question["options"] if kind == "choice" else question.get("levels", [0, 1]))
                values = values[:count]
                if qid in mapping:
                    values, winner = mapping[qid].restore(values)
                else:
                    winner = max(range(count), key=values.__getitem__)
                probabilities[qid], winners[qid] = values, winner
            results.append(Prediction(probabilities, winners))
        return results

    @torch.inference_mode()
    def predict(self, rows, *, encoded=None):
        cpu_batch, examples, orders = self.pack(rows, questions_only=encoded is not None)
        batch = self.to_device(cpu_batch)
        return self.unpack(self.forward(batch, encoded=encoded), batch, examples, orders)

    @torch.inference_mode()
    def run(self, rows):
        sync(self.device)
        start = perf_counter()
        cpu_batch, examples, orders = self.pack(rows)
        packed = perf_counter()
        batch = self.to_device(cpu_batch)
        sync(self.device)
        start_forward = perf_counter()
        output = self.forward(batch)
        sync(self.device)
        forward = perf_counter() - start_forward
        predictions = self.unpack(output, batch, examples, orders)
        return predictions, {"collation_ms": (packed - start) * 1e3,
                             "forward_ms": forward * 1e3,
                             "inference_ms": (perf_counter() - start) * 1e3}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
