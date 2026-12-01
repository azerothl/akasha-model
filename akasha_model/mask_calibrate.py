"""Per-type temperature calibration for MASK checkpoints (#87).

Fits one strictly positive temperature per question type (choice/score/noul)
on a held-out calibration split, then writes a new checkpoint whose config
and ``temperature`` buffer agree. Fitting collects logits with all
temperatures set to 1, so an already-calibrated checkpoint is refitted from
its raw scores. The gate thresholds and deterministic rules are untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .checkpoints import load_checkpoint_payload
from .decision import MaskCollator, build_mask_model, decision_logits, save_decision_checkpoint
from .model import select_device
from .multitask import MultiQuestionDataset, validate_multi
from .rewards import temperature_bucket
from .sequence import QTYPE_NAMES, QTYPES, serialize_state
from .typed_decisions import _load_jsonl, evaluate_typed_records, summarise_typed_records


def load_disjoint_splits(paths: dict[str, Path]) -> tuple[dict, dict]:
    rows_by_split, manifest = {}, {}
    used: dict[str, set[str]] = {}
    for name, path in paths.items():
        rows = _load_jsonl(path)
        if not rows:
            raise ValueError(f"empty {name} split")
        states = {serialize_state(validate_multi(row).context) for row in rows}
        for previous, other in used.items():
            if states & other:
                raise ValueError(f"{name} overlaps {previous} by context")
        used[name] = states
        rows_by_split[name] = rows
        manifest[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "rows": len(rows), "unique_contexts": len(states)}
    return rows_by_split, manifest


def _fit_temperature(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> float:
    """Minimise soft-label NLL, which is convex in inverse temperature."""
    logits = np.where(mask, logits, 0).astype(np.float64)
    expected = (targets * logits).sum(-1)

    def derivative(scale: float) -> float:
        scaled = np.where(mask, logits * scale, -np.inf)
        probs = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        return float(((probs * logits).sum(-1) / probs.sum(-1) - expected).mean())

    # A flat objective (for example singleton options) keeps the identity.
    if abs(derivative(1.0)) < 1e-12:
        return 1.0
    low, high = 0.01, 100.0
    for _ in range(60):
        middle = (low + high) / 2
        if derivative(middle) < 0:
            low = middle
        else:
            high = middle
    return 2.0 / (low + high)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fit one positive temperature by minimising hard-label NLL."""
    if not logits.numel():
        return 1.0
    mask = logits != -1e4
    if not torch.isfinite(logits[mask]).all():
        raise ValueError("non-finite calibration logits")
    targets = F.one_hot(labels, num_classes=logits.shape[1])
    return _fit_temperature(logits.detach().cpu().numpy(), targets.cpu().numpy(), mask.cpu().numpy())


@torch.no_grad()
def collect_logits(model, loader, device) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Collect raw (T=1) logits and labels grouped by question type."""
    previous = model.temperature.detach().clone()
    model.set_temperature([1.0, 1.0, 1.0])
    model.eval()
    collected: dict[int, list[list[torch.Tensor]]] = {kind: [[], []] for kind in QTYPES.values()}
    try:
        for host_batch in loader:
            batch = {
                name: value.to(device) if isinstance(value, torch.Tensor) else value
                for name, value in host_batch.items()
            }
            logits = decision_logits(model, batch)
            masked = logits.masked_fill(~batch["marker_mask"], -1e4)
            for kind in QTYPES.values():
                rows = batch["qtype"] == kind
                if bool(rows.any()):
                    collected[kind][0].append(masked[rows].cpu())
                    collected[kind][1].append(batch["label"][rows].cpu())
    finally:
        model.temperature.copy_(previous)
    result = {}
    for kind, (logits_rows, label_rows) in collected.items():
        if logits_rows:
            width = max(row.shape[1] for row in logits_rows)
            padded = [
                F.pad(row, (0, width - row.shape[1]), value=-1e4) for row in logits_rows
            ]
            result[kind] = (torch.cat(padded), torch.cat(label_rows))
    return result


def fit_temperatures(model, loader, device) -> list[float]:
    """Return ``[choice, score, noul]`` temperatures (1.0 when a type is absent)."""
    collected = collect_logits(model, loader, device)
    temperatures = [1.0, 1.0, 1.0]
    for kind, (logits, labels) in collected.items():
        temperatures[kind] = fit_temperature(logits, labels)
    return temperatures


def _metrics(records: list[dict]) -> dict:
    def coverage_curve(group):
        ranked = sorted(group, key=lambda row: -row["max_probability"])
        errors, curve = 0, []
        for i, record in enumerate(ranked, start=1):
            errors += 1 - record["label_correct"]
            if i == len(ranked) or record["max_probability"] != ranked[i]["max_probability"]:
                curve.append({"threshold": record["max_probability"],
                              "coverage": i / len(ranked), "error_rate": errors / i})
        return curve

    groups: dict[str, list[dict]] = {name: [] for name in ("all", *QTYPE_NAMES.values())}
    kind_indices = {name: index for index, name in QTYPE_NAMES.items()}
    for record in records:
        kind = record["kind"]
        bucket = temperature_bucket(kind_indices[kind], record["cardinality"])
        groups["all"].append(record)
        groups[kind].append(record)
        groups.setdefault(bucket, []).append(record)
    return {
        name: {**summarise_typed_records(group)["all"], "coverage_error": coverage_curve(group)}
        for name, group in groups.items() if group
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate a MASK checkpoint per question type")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("calibration_data", type=Path, help="held-out JSONL split")
    parser.add_argument("--output", type=Path, default=Path("runs/mask-calibrated.pt"))
    for name in ("train", "validation", "test", "report"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument(
        "--allow-unsafe-pickle", action="store_true",
        help="only for a fully trusted legacy checkpoint that weights_only cannot read",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    audited = (args.train, args.validation, args.test, args.report)
    if any(audited) and not all(audited):
        parser.error("--train, --validation, --test and --report must be provided together")
    paths = [path for path in (args.checkpoint, args.calibration_data, args.output, *audited) if path]
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("checkpoint, outputs and splits must have distinct paths")
    splits = {"calibration": args.calibration_data}
    if args.report:
        splits.update(train=args.train, validation=args.validation, test=args.test)
    rows, manifest = load_disjoint_splits(splits)

    device = select_device(args.device)
    payload = load_checkpoint_payload(args.checkpoint, allow_unsafe_pickle=args.allow_unsafe_pickle)
    model, tokenizer = build_mask_model(payload, device)
    config = payload["config"]
    budget = (int(config.get("max_len", 768)), int(config.get("head_max_len", 384)),
              int(config.get("option_max_len", 48)))
    layout = str(config.get("mask_layout", "schema_first"))
    compact = bool(config.get("mix_compact_state"))
    collator = MaskCollator(tokenizer, *budget, layout="schema_first" if layout == "mix" else layout,
                            mix_compact_state=compact)
    loader = DataLoader(MultiQuestionDataset(args.calibration_data), batch_size=args.batch_size,
                        collate_fn=collator)
    model.set_temperature([1.0, 1.0, 1.0])
    collected = collect_logits(model, loader, device)
    temperatures = [fit_temperature(*collected[kind]) if kind in collected else 1.0
                    for kind in QTYPE_NAMES]
    calibration = {"splits": manifest, "temperatures": temperatures,
                   "questions_by_type": {name: len(collected[kind][1]) if kind in collected else 0
                                         for kind, name in QTYPE_NAMES.items()}}

    def evaluate():
        return _metrics(evaluate_typed_records(
            model, tokenizer, rows["test"], device, *budget, batch_size=args.batch_size,
            layout=layout, mix_compact_state=compact,
        )[1])

    before = evaluate() if args.report else None
    model.set_temperature(temperatures)
    after = evaluate() if args.report else None
    extra = {key: value for key, value in payload.items() if key not in {"kind", "config", "state_dict"}}
    save_decision_checkpoint(args.output, model, config, {**extra, "calibration": calibration})
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({**calibration, "before": before, "after": after}, indent=2)
                               + "\n", encoding="utf-8")
    print(json.dumps({"checkpoint": str(args.output), "temperatures": dict(zip(QTYPE_NAMES.values(), temperatures, strict=True)),
                      "device": str(device)}))


if __name__ == "__main__":
    main()
