"""Paired MASK ablations and activation memory profiling on official typed decisions."""

from __future__ import annotations

import argparse
import json
import platform
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from akasha_model.decision import MaskCollator, decision_logits, load_decision_checkpoint, make_decision_model, save_decision_checkpoint
from akasha_model.model import select_device
from akasha_model.multitask import MultiQuestionDataset
from akasha_model.rewards import temperature_bucket
from akasha_model.rlcd import _build_optimiser, grpo_loss, move, run_epoch
from akasha_model.sequence import QTYPES, render_options, mask_question_from_row
from akasha_model.typed_decisions import evaluate_typed_records, summarise_typed_records
from run_rlcd_ablation import SEEDS, prepare, read_jsonl, state_key, write_jsonl


ARMS = {
    "canonical_uniform": (True, False, "marker"),
    "displayed_uniform": (False, False, "marker"),
    "canonical_balanced": (True, True, "marker"),
    "canonical_span": (True, False, "marker_span_mean"),
}


def synchronise(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def shuffled_contexts(rows):
    indices = list(range(len(rows)))
    random.Random(20260924).shuffle(indices)
    donors = dict(zip(indices, indices[1:] + indices[:1]))
    return [dict(row, context=rows[donors[index]]["context"]) for index, row in enumerate(rows)]


def _token_budget(records):
    groups = defaultdict(list)
    for row in records:
        groups[temperature_bucket(QTYPES[row["kind"]], row["cardinality"])].append(row["token_budget"])
    return {bucket: {field: sum(item[field] for item in items) for field in items[0]}
            | {"questions": len(items), **{
                f"{section}_truncated_questions": sum(item[f"{section}_kept"] < item[f"{section}_total"]
                                                      for item in items)
                for section in ("state", "option")}}
            for bucket, items in groups.items()}


def evaluate(model, tokenizer, config, rows, device, args):
    budget = (config["max_len"], config["head_max_len"], config["option_max_len"])
    long = {(index, question["id"]) for index, row in enumerate(rows)
            for question in row["questions"] if any(
                len(tokenizer.encode(option)) > config["option_max_len"] for option in
                render_options(mask_question_from_row(question)))}
    controls = {"test": rows, "shuffled": shuffled_contexts(rows),
                "removed": [dict(row, context=[]) for row in rows]}
    result = {}
    evaluate_typed_records(model, tokenizer, rows[:args.batch_size], device, *budget)
    for name, examples in controls.items():
        synchronise(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        permutations = 4 if name == "test" else 1
        summary, records = evaluate_typed_records(
            model, tokenizer, examples, device, *budget, batch_size=args.batch_size,
            permutations=permutations,
        )
        synchronise(device)
        result[name] = {"metrics": summary,
                        "long_options": summarise_typed_records([
                            row for row in records if (row["row_index"], row["question_id"]) in long
                        ], permutations),
                        "token_budget": _token_budget(records),
                        "seconds": perf_counter() - start,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
                        if device.type == "cuda" else None}
    return result


def ablations(args, files, config, device, report):
    test = read_jsonl(files["test"])
    train = MultiQuestionDataset(files["train"])
    validation = MultiQuestionDataset(files["validation"])
    arms = ARMS if args.noul_repeat == 1 else {
        name: ARMS[name] for name in ("canonical_uniform", "canonical_balanced")
    }
    for seed in args.seeds:
        report["runs"][str(seed)] = runs = {}
        for name, (canonical, balanced, pooling) in arms.items():
            torch.manual_seed(seed)
            cfg = {**config, "option_pooling": pooling, "type_balance": balanced}
            model, tokenizer = make_decision_model(cfg, device)
            collator = MaskCollator(tokenizer, args.max_len, args.head_max_len,
                                    args.option_max_len, args.group_size, seed)

            def collate(examples, collator=collator, canonical=canonical):
                batch = collator(examples)
                if not canonical:
                    batch.pop("option_order")
                return batch

            training = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
            valid = DataLoader(validation, batch_size=args.batch_size, collate_fn=MaskCollator(
                tokenizer, args.max_len, args.head_max_len, args.option_max_len,
            ))
            optimise = SimpleNamespace(learning_rate=3e-4, encoder_learning_rate=3e-4,
                                       spherical_weight=0.5, ranked_weight=1.0, policy_weight=1.0,
                                       type_balance=balanced)
            optimiser = _build_optimiser(model, optimise)
            checkpoint = args.output / f"{seed}-{name}.pt"
            best = float("inf")
            for _ in range(args.epochs):
                run_epoch(model, training, device, optimiser, optimise)
                with torch.no_grad():
                    loss = run_epoch(model, valid, device, None, optimise)["total"]
                if loss < best:
                    best = loss
                    save_decision_checkpoint(checkpoint, model, cfg)
            del model, optimiser
            model, tokenizer, _ = load_decision_checkpoint(checkpoint, device)
            runs[name] = evaluate(model, tokenizer, cfg, test, device, args)
            write_report(args, report)
            print(f"seed={seed} arm={name} validation_loss={best:.4f}", flush=True)
            del model
    report["paired_accuracy_deltas"] = {}
    for arm in arms.keys() - {"canonical_uniform"}:
        differences = {}
        for kind in ("choice", "score", "noul"):
            deltas = [runs[arm]["test"]["metrics"][kind]["label_accuracy"]
                      - runs["canonical_uniform"]["test"]["metrics"][kind]["label_accuracy"]
                      for runs in report["runs"].values()]
            differences[kind] = {"by_seed": deltas, "mean": mean(deltas),
                                 "sample_sd": stdev(deltas) if len(deltas) > 1 else None}
        report["paired_accuracy_deltas"][arm] = differences


def profile(args, files, config, device, report):
    data = MultiQuestionDataset(files["train"])
    reference = None
    for checkpointing in (False, True):
        torch.manual_seed(args.seeds[0])
        model, tokenizer = make_decision_model(config, device)
        if checkpointing:
            model.enable_activation_checkpointing()
        model.train()
        collate = MaskCollator(tokenizer, args.max_len, args.head_max_len, args.option_max_len,
                               args.group_size)
        optimise = SimpleNamespace(learning_rate=1e-4, encoder_learning_rate=2.5e-5)
        optimiser = _build_optimiser(model, optimise)
        updates, questions, rows, lengths, questions_per_row = [], 0, 0, [], []
        for i in range(args.warmup + args.updates):
            chunk = [data[index] for index in range(i * args.batch_size, (i + 1) * args.batch_size)]
            batch = move(collate(chunk), device)
            count = batch["input_ids"].shape[0] // args.group_size
            optimiser.zero_grad(set_to_none=True)
            synchronise(device)
            if i == args.warmup and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            logits = decision_logits(model, batch)
            loss = grpo_loss(logits, batch, 0.5, 1.0, 1.0)["total"]
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimiser.step()
            synchronise(device)
            elapsed = perf_counter() - start
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise ValueError("non-finite logits or loss")
            if i == 0:
                observed = float(loss), logits.detach().cpu(), float(grad_norm)
                if reference is None:
                    reference = observed
                else:
                    for actual, expected in zip(observed, reference):
                        torch.testing.assert_close(torch.as_tensor(actual), torch.as_tensor(expected))
            if i >= args.warmup:
                updates.append(elapsed)
                questions += count
                rows += len(chunk)
                lengths.extend(batch["attention_mask"].sum(-1).tolist())
                questions_per_row.extend(len(row.questions) for row in chunk)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        del optimiser, logits, loss, batch
        model.eval()
        test = read_jsonl(files["test"])
        metrics = evaluate_typed_records(model, tokenizer, test, device, args.max_len,
                                         args.head_max_len, args.option_max_len,
                                         batch_size=args.batch_size)[0]
        report["runs"]["checkpointed" if checkpointing else "reference"] = {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "max_allocated_bytes": peak, "mean_update_s": mean(updates),
            "questions_per_s": questions / sum(updates), "rows_per_s": rows / sum(updates),
            "lengths_min_mean_max": [min(lengths), mean(lengths), max(lengths)],
            "questions_per_row_min_mean_max": [min(questions_per_row), mean(questions_per_row),
                                                 max(questions_per_row)],
            "test": metrics,
        }
        del model


def write_report(args, report):
    (args.output / "experiment.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("ablation", "profile"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--encoder", choices=("tiny", "hf"), default="tiny")
    parser.add_argument("--hf-model", default="bert-base-uncased")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--noul-repeat", type=int, default=1,
                        help="repeat Noul questions in training only and compare uniform vs balanced")
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--head-max-len", type=int, default=280)
    parser.add_argument("--option-max-len", type=int, default=72)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--updates", type=int, default=12)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.group_size, args.warmup, args.updates, args.noul_repeat) < 1:
        parser.error("budgets must be positive")
    device = select_device(args.device)
    manifest = prepare(args.data_dir, args.output)
    files = {name: args.output / "data" / f"{name}.jsonl" for name in ("train", "validation")}
    files["test"] = args.data_dir / "test.jsonl"
    train_rows = read_jsonl(files["train"])
    calibration = [row for row in train_rows if int(state_key(row)[:12], 16) % 10 == 1]
    training = [row for row in train_rows if int(state_key(row)[:12], 16) % 10 != 1]
    if not training or not calibration:
        raise ValueError("empty internal training or calibration subset")
    if args.noul_repeat > 1:
        for row in training:
            noul = [question for question in row["questions"] if question["type"] == "noul"]
            for repeat in range(1, args.noul_repeat):
                row["questions"].extend(dict(question, id=f"{question['id']}-repeat-{repeat}")
                                        for question in noul)
    files["train"] = args.output / "data" / "training.jsonl"
    write_jsonl(files["train"], training)
    write_jsonl(args.output / "data" / "calibration.jsonl", calibration)
    config = {"encoder": args.encoder, "hf_model": args.hf_model, "width": 32,
              "encoder_layers": 1, "encoder_heads": 4, "head_layers": 1, "dropout": 0.1,
              "max_len": args.max_len, "head_max_len": args.head_max_len,
              "option_max_len": args.option_max_len}
    report = {"mode": args.mode, "source_split": {key: value for key, value in manifest.items()
              if key in {"counts", "source_train_sha256", "source_test_sha256", "internal_split"}},
              "settings": {**config, "seeds": args.seeds, "epochs": args.epochs,
                           "batch_size": args.batch_size, "group_size": args.group_size,
                           "noul_repeat": args.noul_repeat,
                           "updates": args.updates, "warmup": args.warmup},
              "machine": {"python": platform.python_version(), "platform": platform.platform(),
                          "torch": torch.__version__, "cuda": torch.version.cuda,
                          "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                          "threads": torch.get_num_threads()}, "runs": {}}
    report["source_split"]["calibration"] = {"rule": "hash modulo 10 == 1",
                                                "training_rows": len(training),
                                                "calibration_rows": len(calibration)}
    report["source_split"]["training_question_counts"] = {
        kind: sum(1 for row in training for question in row["questions"] if question["type"] == kind)
        for kind in QTYPES
    }
    runner = ablations if args.mode == "ablation" else profile
    runner(args, files, config, device, report)
    write_report(args, report)


if __name__ == "__main__":
    main()
