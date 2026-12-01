"""Matched-budget MASK distillation and shared-state architecture pilot."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader

from akasha_model.checkpoints import ARCH_BYTE_MULTITASK, ARCH_MASK
from akasha_model.decision import MaskCollator, make_decision_model, save_decision_checkpoint
from akasha_model.model import select_device
from akasha_model.multitask import MultiQuestionCollator, MultiQuestionTinyScorer, validate_multi
from akasha_model.multitask_train import run_epoch as run_byte
from akasha_model.rlcd import run_epoch as run_mask
from akasha_model.selective_risk import fit_and_audit

from benchmark_typed_gate import LocalScorer, fixtures, quality, views


MASK = {"encoder": "tiny", "width": 32, "encoder_layers": 1, "encoder_heads": 4,
        "head_layers": 1, "max_len": 384, "head_max_len": 160, "option_max_len": 32}
BYTE = {"context_tokens": 384, "question_tokens": 160, "option_tokens": 32}
ARGS = SimpleNamespace(spherical_weight=0.5, ranked_weight=1.0, policy_weight=0.0, type_balance=False)


class SharedStateScorer(MultiQuestionTinyScorer):
    """One bidirectional state encoding, with existing isolated typed heads."""

    def __init__(self):
        super().__init__(width=32, rank=32, context_tokens=BYTE["context_tokens"],
                         question_tokens=BYTE["question_tokens"])
        self.state_layer = nn.TransformerEncoderLayer(
            32, 4, 128, dropout=0.1, batch_first=True, norm_first=True,
        )

    def _pool(self, ids, mask, positions=None):
        if positions is not self.context_position:
            return super()._pool(ids, mask, positions)
        valid = mask.unsqueeze(-1)
        hidden = self.embedding(ids) + positions(torch.arange(ids.shape[1], device=ids.device))
        hidden = self.state_layer(hidden, src_key_padding_mask=~mask)
        return hidden.masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1)


def adapter(model, device, tokenizer=None):
    architecture = ARCH_BYTE_MULTITASK if tokenizer is None else ARCH_MASK
    return LocalScorer(SimpleNamespace(architecture=architecture, model=model,
                                      config=BYTE if tokenizer is None else MASK,
                                      tokenizer=tokenizer, extra={}), device)


def training_batches(rows, collator, batch_size, seed):
    return DataLoader([validate_multi(row) for row in rows], batch_size=batch_size, shuffle=True,
                      collate_fn=collator, generator=torch.Generator().manual_seed(seed))


def learn_mask(model, tokenizer, rows, device, args, seed, policy_weight=0.0):
    collator = MaskCollator(tokenizer, MASK["max_len"], MASK["head_max_len"], MASK["option_max_len"],
                            args.group_size, seed)
    batches = training_batches(rows, collator, args.batch_size, seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4)
    losses = []
    options = SimpleNamespace(**(vars(ARGS) | {"policy_weight": policy_weight}))
    for _ in range(args.epochs):
        losses.append(run_mask(model, batches, device, optimiser, options)["total"])
    return losses


def learn_byte(model, rows, device, args, seed):
    batches = training_batches(rows, MultiQuestionCollator(**BYTE), args.batch_size, seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return [run_byte(model, batches, device, optimiser)["total"] for _ in range(args.epochs)]


def predict(scorer, rows, batch_size):
    return [prediction for index in range(0, len(rows), batch_size)
            for prediction in scorer.run(rows[index:index+batch_size])[0]]


def distillation_rows(distributions, rows):
    return [{**row, "questions": [{**question, "target": [
        sum(values) / len(values) for values in zip(
            *(teacher[index].probabilities[question["id"]] for teacher in distributions), strict=True,
        )]} for question in row["questions"]]} for index, row in enumerate(rows)]


def evaluated(model, calibration, test, args):
    baseline, observations = quality(test, predict(model, test, args.batch_size))
    original_cal = quality(calibration, predict(model, calibration, args.batch_size))[1]
    removed = views(test, "removed")
    return {"test": baseline, "context_removed": quality(removed, predict(model, removed, args.batch_size))[0],
            "selective_risk": fit_and_audit(original_cal, observations)}


def profile_questions(scorer, row, repeats):
    results = {}
    for count in (1, 4, 16):
        first = row["questions"][0]
        sample = {**row, "questions": [first] + [dict(question, id=f"extra-{i}") for i, question in
            enumerate((row["questions"][1:] * 4)[:count - 1])]}
        for _ in range(3):
            scorer.run([sample])
        measurements = [scorer.run([sample]) for _ in range(repeats)]
        scores = measurements[-1][0][0].probabilities[first["id"]]
        if count == 1:
            reference = scores
        results[str(count)] = {"latency_ms": {key: np.percentile(
            [timing[key] for _, timing in measurements], [50, 95]).tolist()
            for key in measurements[0][1]},
                               "max_probability_change": max(abs(a - b) for a, b in zip(scores, reference,
                                                                                         strict=True))}
    return results


def experiment(args, device):
    base, transfer, calibration, test = (fixtures(name, args.families)
        for name in ("train", "transfer", "calibration", "test"))
    report = {"protocol": "synthetic gate pilot v1", "families_per_partition": args.families,
              "device": str(device), "batch_size": args.batch_size, "epochs_per_stage": args.epochs,
              "group_size": args.group_size, "teacher_data": "synthetic training split from this repository",
              "teachers": ["Tiny MASK on hard labels", "Byte multitask on hard labels"],
              "teacher_combination": "equal probability mean, transfer split only",
              "models": {}}
    for seed in args.seeds:
        models = report["models"][str(seed)] = {}
        torch.manual_seed(seed + 1000)
        teacher, tokenizer = make_decision_model(MASK, device)
        learn_mask(teacher, tokenizer, base, device, args, seed + 1000)
        teacher_byte = MultiQuestionTinyScorer(width=32, rank=32,
            context_tokens=BYTE["context_tokens"], question_tokens=BYTE["question_tokens"]).to(device)
        learn_byte(teacher_byte, base, device, args, seed + 1001)
        teachers = [adapter(teacher, device, tokenizer), adapter(teacher_byte, device)]
        teacher_outputs = [predict(scorer, transfer, args.batch_size) for scorer in teachers]
        targets = distillation_rows(teacher_outputs, transfer)
        models["teacher_diagnostics"] = {name: quality(transfer, predictions)[0]
            for name, predictions in zip(("mask", "byte"), teacher_outputs, strict=True)}
        torch.manual_seed(seed)
        initial, tokenizer = make_decision_model(MASK, device)
        learn_mask(initial, tokenizer, base, device, args, seed)
        for arm, rows, policy_weight in (("hard", transfer, 0.0), ("distilled", targets, 0.0),
                                         ("distilled_rlcd", targets, 1.0)):
            torch.manual_seed(seed + 1)
            model, _ = make_decision_model(MASK, device)
            model.load_state_dict(initial.state_dict())
            losses = learn_mask(model, tokenizer, rows, device, args, seed + 1, policy_weight)
            scorer = adapter(model, device, tokenizer)
            models[arm] = evaluated(scorer, calibration, test, args) | {"stage_two_losses": losses}
            if arm == "hard":
                models[arm]["request_scaling"] = profile_questions(scorer, test[0], args.repeats)
                save_decision_checkpoint(args.output.parent / f"gate-pilot-mask-{seed}.pt", model, MASK)
        torch.manual_seed(seed)
        shared = SharedStateScorer().to(device)
        learn_byte(shared, base, device, args, seed)
        learn_byte(shared, transfer, device, args, seed + 1)
        scorer = adapter(shared, device)
        models["shared_state"] = evaluated(scorer, calibration, test, args)
        models["shared_state"]["parameters"] = sum(parameter.numel() for parameter in shared.parameters())
        models["hard"]["parameters"] = sum(parameter.numel() for parameter in initial.parameters())
        models["shared_state"]["request_scaling"] = profile_questions(scorer, test[0], args.repeats)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"completed seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.families, args.epochs, args.batch_size, args.threads, args.repeats) < 1 or args.group_size < 2:
        parser.error("budgets must be positive and group size at least 2")
    torch.set_num_threads(args.threads)
    random.seed(0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    experiment(args, select_device(args.device))


if __name__ == "__main__":
    main()
