"""CPU experiment with an optional UTF-8 byte n-gram context encoder."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from akasha_model.multitask import MultiQuestionCollator, MultiQuestionDataset, MultiQuestionTinyScorer
from akasha_model.multitask_eval import evaluate
from akasha_model.multitask_train import run_epoch
from akasha_model.offline import measure_rss_mb
from compare_mask_training import shuffled_contexts
from run_rlcd_ablation import SEEDS, prepare, read_jsonl, write_jsonl


class NgramContextScorer(MultiQuestionTinyScorer):
    """Change the state representation only. The question and option heads stay shared."""

    def __init__(self, table_size, width, max_score_levels):
        super().__init__(width, width, table_size, 512, max_score_levels)
        self.buckets = table_size
        self.context_position = nn.EmbeddingBag(table_size, width, mode="mean", padding_idx=0)

    def _pool(self, ids, mask, positions=None):
        if positions is not self.context_position:
            return super()._pool(ids, mask, positions)
        grams = []
        for n in range(1, min(4, ids.shape[1]) + 1):
            windows = ids.unfold(1, n, 1)
            hashes = torch.full_like(windows[:, :, 0], n)
            for byte in windows.unbind(2):
                hashes = (hashes * 1000003 + byte) % (self.buckets - 1)
            grams.append((hashes + 1).masked_fill(~mask[:, n - 1:], 0))
        return positions(torch.cat(grams, dim=1))


def tagged_tests(rows, destination):
    tool_names = re.compile(r"\b(?:tools?|functions?|mcp|tool_(?:name|calls?))\b", re.IGNORECASE)
    paths = re.compile(r"(?:[A-Za-z]:[\\/]|(?:[\w.-]+/){2,})")
    signatures = {}
    labels = defaultdict(set)
    for index, row in enumerate(rows):
        for question in row["questions"]:
            signature = json.dumps({key: value for key, value in question.items()
                                    if key not in {"id", "label", "target"}}, sort_keys=True)
            signatures[index, question["id"]] = signature
            labels[signature].add(question["label"])

    cases = {"test": rows, "shuffled": shuffled_contexts(rows),
             "removed": [dict(row, context=[]) for row in rows]}
    for name in ("tool_names", "paths", "json", "context_required"):
        for control in ("test", "shuffled", "removed"):
            examples = []
            for index, (original, candidate) in enumerate(zip(rows, cases[control])):
                state = original["context"]
                text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
                questions = []
                for question in original["questions"]:
                    config = signatures[index, question["id"]]
                    if name == "json":
                        match = isinstance(state, (dict, list)) or text.lstrip().startswith(("{", "["))
                    elif name == "paths":
                        match = paths.search(text) or paths.search(config)
                    elif name == "tool_names":
                        match = (original.get("workflow") == "agent_trace_observability"
                                 or tool_names.search(question["instructions"]))
                    else:
                        match = len(labels[config]) > 1
                    if match:
                        questions.append(question)
                if questions:
                    examples.append(dict(candidate, questions=questions))
            if examples:
                cases[f"{name}_{control}"] = examples
    result = {}
    for name, examples in cases.items():
        result[name] = destination / f"{name}.jsonl"
        write_jsonl(result[name], examples)
    return result


@torch.no_grad()
def benchmark(model, test, collator, batch_size, iterations):
    samples = [collator(test[start:start + batch_size])
               for start in range(0, len(test), batch_size) if len(test) - start >= batch_size]
    if not samples:
        samples = [collator(test)]
    model.eval()
    for sample in samples[:min(8, len(samples))]:
        model(sample)
    times = []
    rss_mb = [measure_rss_mb()]
    for index in range(iterations):
        sample = samples[index % len(samples)]
        start = perf_counter()
        model(sample)
        times.append((perf_counter() - start) * 1000)
        rss_mb.append(measure_rss_mb())
    return {"forward_batch_ms_p50": float(np.percentile(times, 50)),
            "forward_batch_ms_p95": float(np.percentile(times, 95)),
            "batch_rows": samples[0]["states"]["context_ids"].shape[0],
            "context_padded_bytes_min_max": [min(batch["states"]["context_ids"].shape[1] for batch in samples),
                                             max(batch["states"]["context_ids"].shape[1] for batch in samples)],
            "sampled_process_rss_mib_max": max(value for value in rss_mb if value is not None)
            if any(value is not None for value in rss_mb) else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--short", type=int, default=384)
    parser.add_argument("--long", type=int, default=1536)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=40)
    args = parser.parse_args()
    if min(args.short, args.width, args.batch_size, args.threads, args.epochs, args.iterations) < 1 or args.long <= args.short:
        parser.error("budgets must be positive and --long must exceed --short")
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    manifest = prepare(args.data_dir, args.output)
    train = MultiQuestionDataset(args.output / "data" / "train.jsonl")
    validation = MultiQuestionDataset(args.output / "data" / "validation.jsonl")
    test = read_jsonl(args.data_dir / "test.jsonl")
    test_paths = tagged_tests(test, args.output / "controls")
    benchmark_examples = MultiQuestionDataset(test_paths["test"]).examples
    settings = {**vars(args), "data_dir": str(args.data_dir), "output": str(args.output),
                "seeds": SEEDS, "learning_rate": 2e-3, "question_bytes": 512, "option_bytes": 384}
    report = {"runs": {}, "config": settings, "official_splits": manifest,
              "machine": {"python": platform.python_version(), "platform": platform.platform(),
                          "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                          "torch": torch.__version__}, "seed_mean_and_sample_sd": {}}
    cases = {"byte_short": (False, args.short), "byte_long": (False, args.long),
             "ngram_short": (True, args.short), "ngram_long": (True, args.long)}
    for seed in SEEDS:
        report["runs"][str(seed)] = runs = {}
        for name, (hashed, length) in cases.items():
            torch.manual_seed(seed)
            if hashed:
                model = NgramContextScorer(args.long, args.width, 10)
            else:
                model = MultiQuestionTinyScorer(args.width, args.width, args.long, 512, 10)
            collator = MultiQuestionCollator(length, 512, 384, 10)
            optimiser = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
            train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collator,
                                      generator=torch.Generator().manual_seed(seed))
            val_loader = DataLoader(validation, batch_size=args.batch_size, collate_fn=collator)
            best, best_weights = float("inf"), None
            for _ in range(args.epochs):
                run_epoch(model, train_loader, device, optimiser)
                with torch.no_grad():
                    loss = run_epoch(model, val_loader, device)["total"]
                if loss < best:
                    best = loss
                    best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
            model.load_state_dict(best_weights)
            timed = benchmark(model, benchmark_examples, collator, args.batch_size, args.iterations)
            metrics = {label: evaluate(model, path, device, args.batch_size, context_tokens=length)
                       for label, path in test_paths.items()}
            runs[name] = {"parameters": sum(parameter.numel() for parameter in model.parameters()),
                          "latency": timed, "quality": metrics}
            print(f"seed={seed} case={name} validation_loss={best:.4f}", flush=True)
    for arm in cases:
        by_seed = [runs[arm] for runs in report["runs"].values()]
        report["seed_mean_and_sample_sd"][arm] = {}
        for control in test_paths:
            result = {}
            for kind, metric in (("choice", "top1"), ("score", "exact_accuracy"), ("noul", "accuracy")):
                values = [run["quality"][control][kind].get("default", {}).get(metric) for run in by_seed]
                if all(value is not None for value in values):
                    result[kind] = {"mean": mean(values), "sample_sd": stdev(values)}
            report["seed_mean_and_sample_sd"][arm][control] = result
    (args.output / "experiment.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
