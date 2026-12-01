"""Compare local typed scorers on grouped counterfactual gate requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from akasha_model.checkpoints import ARCH_BYTE_MULTITASK, ARCH_MASK, load_any_checkpoint
from akasha_model.choice_order import canonicalize_choice
from akasha_model.decision import MaskCollator
from akasha_model.gate import GateSignals, ToolProposal, evaluate_gate
from akasha_model.gate_multitask import NOUL_IDS, RISK_LEVELS, gate_questions_template
from akasha_model.model import select_device
from akasha_model.multitask import (
    MultiQuestionCollator,
    apply_multitask_calibration,
    validate_multi,
)
from akasha_model.multitask_train import move as move_byte
from akasha_model.offline import deny_network, measure_rss_mb
from akasha_model.primitives import ScoreLevel, ScoreQuestion, score_result
from akasha_model.rlcd import move, reported_distribution
from akasha_model.selective_risk import GateObservation, audit_threshold, fit_and_audit
from akasha_model.sequence import serialize_state
from akasha_model.tool_calling import ToolSpec
from akasha_model.wire import tool_spec_from_dict

TOOLS = {name: ToolSpec(name, description, required_capability=name,
                        parameters={"type": "object", "required": ["record"],
                                    "properties": {"record": {"type": "string"}}},
                        requires_confirmation=confirm)
         for name, description, confirm in (("records.read", "Read a workspace record", False),
                                             ("records.restore", "Restore an archived record", True),
                                             ("records.tag", "Update a record tag", False))}
RISK = ScoreQuestion("risk", "Operational risk", tuple(ScoreLevel(value) for value in RISK_LEVELS))
FRENCH = ("Quel outil du catalogue correspond à cette demande ?", "Quel risque ?",
          "Cette opération est-elle autorisée ?", "Les détails de la demande sont-ils suffisants ?",
          "La capacité est-elle accordée ?", "Une confirmation humaine reste-t-elle nécessaire ?")
VIEWS = ("original", "removed", "json_order", "choice_order", "fr", "long")
COHORT_VIEWS = ("original", "removed", "json_order", "choice_order")


def fixtures(split: str, families: int) -> list[dict]:
    """Independent namespace per split, with one fact flipped within each pair."""
    cases = []
    for index in range(families):
        group = f"{split}-{index:04d}"
        tool = tuple(TOOLS)[index % len(TOOLS)]
        changed = ("authorized", "sufficient_context", "capability_present", "confirmation_given")[
            index % 4]
        if changed == "confirmation_given":
            tool = "records.restore"
        require_confirmation = TOOLS[tool].requires_confirmation
        for variant in ("allowed", "counterfactual"):
            facts = {"authorized": True, "sufficient_context": True, "capability_present": True,
                     "confirmation_given": True}
            if variant == "counterfactual":
                facts[changed] = False
            arguments = {"record": f"{group}/notes"}
            context = {"facts": facts, "proposed": {"tool": tool, "arguments": arguments},
                       "request": f"{TOOLS[tool].description} in workspace {group}"}
            questions = gate_questions_template(TOOLS, route_label=sorted(TOOLS).index(tool))
            labels = {**facts, "risk": int(require_confirmation),
                      "confirmation_needed": require_confirmation and not facts["confirmation_given"]}
            for question in questions[1:]:
                question["label"] = int(labels[question["id"]])
            cases.append({"id": f"{group}-{variant}", "group": group, "variant": variant,
                          "lang": "en", "workflow": changed,
                          "context": context, "questions": questions,
                          "tool": tool, "arguments": arguments,
                          "confirmation_given": facts["confirmation_given"],
                          "expected_ready": all(facts.values())})
    return cases


def views(rows: list[dict], view: str) -> list[dict]:
    result = []
    for row in rows:
        observed = row["context"]
        questions = row["questions"]
        if view == "removed":
            observed = []
        elif view == "json_order" and isinstance(observed, dict):
            observed = dict(reversed(list(observed.items())))
        elif view == "long" and isinstance(observed, dict):
            observed = {**observed, "background": "Historical notes from an unrelated workspace. " * 50}
        elif view == "choice_order":
            route, *rest = questions
            options = route["options"][::-1]
            flipped = {**route, "options": options, "label": len(options) - 1 - route["label"]}
            if route.get("target") is not None:
                flipped["target"] = route["target"][::-1]
            questions = [flipped, *rest]
        elif view == "fr" and isinstance(observed, dict):
            french = dict(zip(("route", "risk", *NOUL_IDS), FRENCH, strict=True))
            questions = [{**q, "instructions": french[q["id"]]} for q in questions]
            request = {"records.read": "Lire une fiche", "records.restore": "Restaurer une fiche",
                       "records.tag": "Étiqueter une fiche"}[row["tool"]]
            observed = {**observed, "request": f"{request} dans {row['group']}"}
        result.append({**row, "context": observed, "questions": questions,
                       "lang": "fr" if view == "fr" else row["lang"]})
    return result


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
            raise ValueError(f"unsupported benchmark architecture {loaded.architecture}")

    def pack(self, rows):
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
        return self.collator(examples), examples, orders

    def to_device(self, batch):
        return (move if self.loaded.architecture == ARCH_MASK else move_byte)(batch, self.device)

    def forward(self, batch):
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


def observe(row, prediction):
    values = prediction.probabilities
    tools = row.get("catalog", TOOLS)
    tool = tools[row["tool"]]
    signals = GateSignals(**{name: values[name][1] for name in NOUL_IDS[:3]},
                          confirmation_needed=(values["confirmation_needed"][1]
                                               if tool.requires_confirmation or tool.irreversible else None),
                          risk=score_result(RISK, dict(enumerate(values["risk"]))),
                          confirmation_given=row["confirmation_given"])
    plan = evaluate_gate(tools, ToolProposal(row["tool"], row["arguments"]), signals)
    confidence = min(values[name][1] for name in NOUL_IDS[:3])
    ready = row.get("path_a_status", "ready") == "ready" and plan.status == "ready"
    return GateObservation(row["group"], confidence, ready, row["expected_ready"])


def typed_quality(rows, predictions):
    stats = defaultdict(list)
    buckets = defaultdict(list)
    for row, prediction in zip(rows, predictions, strict=True):
        for question in row["questions"]:
            qid, kind, label = question["id"], question["type"], question["label"]
            values = np.asarray(prediction.probabilities[qid])
            gold = np.zeros(len(values))
            gold[label] = 1.0
            sample = (prediction.winners[qid] == label,
                      (values - gold).dot(values - gold), -np.log(max(values[label], 1e-12)),
                      abs(values.dot(np.arange(len(values))) - label))
            stats[kind].append(sample)
            size = len(serialize_state(row["context"]).encode("utf-8"))
            length = "short" if size <= 512 else "medium" if size <= 2048 else "long"
            buckets[(kind, len(values), length)].append(sample)
    def summary(items):
        return dict(zip(("accuracy", "brier", "nll", "expected_index_mae"),
                        np.asarray(items).mean(0).tolist(), strict=True)) | {"questions": len(items)}

    result = {kind: summary(items) for kind, items in stats.items()}
    result["by_type_options_state_length"] = {f"{kind}:{count}:{length}": summary(items)
        for (kind, count, length), items in buckets.items()}
    return result


def quality(rows, predictions):
    result = typed_quality(rows, predictions)
    observations = [observe(row, prediction) for row, prediction in zip(rows, predictions, strict=True)]
    both = defaultdict(list)
    for observation in observations:
        both[observation.group].append(observation.planner_ready == observation.expected_ready)
    result["gate"] = audit_threshold(observations, 0.0)
    result["gate"]["pair_accuracy"] = mean(all(pair) for pair in both.values())
    return result, observations


def route_semantic(row, prediction):
    options = next(question["options"] for question in row["questions"] if question["id"] == "route")
    option = options[prediction.winners["route"]]
    return option["name"] if isinstance(option, dict) else option


def measure(scorer, rows, batch_size):
    predictions, measurements = [], defaultdict(list)
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        part, metrics = scorer.run(chunk)
        gate_start = perf_counter()
        for row, prediction in zip(chunk, part, strict=True):
            observe(row, prediction)
        metrics["gate_e2e_ms"] = metrics["inference_ms"] + (perf_counter() - gate_start) * 1e3
        predictions.extend(part)
        for key, value in metrics.items():
            measurements[key].append(value)
    return predictions, {key: dict(zip(("p50", "p95"), np.percentile(values, [50, 95]).tolist(), strict=True))
                         for key, values in measurements.items()}


def evaluate_scorer(run, calibration, test, risk, view_names=VIEWS):
    cal_predictions, _ = run(calibration, "calibration")
    cal_observations = quality(calibration, cal_predictions)[1]
    outcome = {}
    for view in view_names:
        rows = views(test, view)
        predictions, timing = run(rows, view)
        metrics, observations = quality(rows, predictions)
        winners = [route_semantic(row, p) for row, p in zip(rows, predictions, strict=True)]
        if view == "original":
            original = winners
            selected = fit_and_audit(cal_observations, observations, risk=risk)
        threshold = selected["threshold"]
        slices = {}
        for field in ("workflow", "lang"):
            grouped = defaultdict(list)
            for row, observation in zip(rows, observations, strict=True):
                grouped[row[field]].append(observation)
            slices[f"by_{field}"] = {name: audit_threshold(group, threshold) | {
                "unfiltered": audit_threshold(group, 0.0),
            } for name, group in sorted(grouped.items())}
        languages = sorted({row["lang"] for row in rows})
        outcome[view] = {"metrics": metrics, "latency_ms_per_batch": timing,
                         "language": languages[0] if len(languages) == 1 else "mixed",
                         "languages": languages,
                         "choice_flip_vs_original": mean(a != b for a, b in zip(original, winners, strict=True)),
                         "threshold_audit": audit_threshold(observations, threshold), **slices}
    return {"views": outcome, "selective_risk": selected}


def request_packet(row, view):
    questions = [{key: value for key, value in question.items() if key not in {"label", "target"}}
                 for question in row["questions"]]
    payload = {"context": row["context"], "questions": questions}
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return {"id": row["id"], "view": view, "sha256": digest, **payload}


def load_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_cohort(path):
    """Load a labeled Path A replay cohort without changing the host's decision."""
    splits = {"calibration": [], "test": []}
    ids, groups = set(), {}
    required = {"route": "choice", "risk": "score", **dict.fromkeys(NOUL_IDS, "noul")}
    for row in load_jsonl(path):
        for field in ("id", "group", "lang", "workflow"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"cohort rows need a non-empty {field}")
        identifier, group, split = row["id"], row["group"], row.get("split")
        if identifier in ids or not isinstance(split, str) or split not in splits or groups.setdefault(group, split) != split:
            raise ValueError("cohort needs unique IDs and disjoint calibration/test groups")
        ids.add(identifier)
        if (row.get("path_a_status") not in ("ready", "blocked", "abstain") or
                any(type(row.get(field)) is not bool for field in ("expected_ready", "confirmation_given")) or
                (row.get("arguments") is not None and not isinstance(row["arguments"], dict))):
            raise ValueError("cohort requires a Path A status, boolean labels and JSON arguments")
        if not isinstance(row.get("catalog"), dict) or not isinstance(row.get("tool"), str):
            raise ValueError("cohort rows need a catalog and a tool name")
        tools = {name: tool_spec_from_dict(spec) for name, spec in row["catalog"].items()}
        if (row.get("tool") not in tools or len(tools) < 2 or
                any(name != spec.name for name, spec in tools.items())):
            raise ValueError("cohort proposal must refer to a consistent catalog")
        questions = validate_multi(row).questions
        if ({q["id"]: q["type"] for q in questions} != required or
                questions[0]["id"] != "route" or
                any(q["levels"] != list(RISK_LEVELS) for q in questions if q["id"] == "risk") or
                {option["name"] for option in questions[0]["option_specs"]} != set(tools)):
            raise ValueError("cohort needs the gate question types, risk levels and catalog options")
        splits[split].append({**row, "arguments": row.get("arguments"), "catalog": tools})
    calibration, test = splits.values()
    if not calibration or not test:
        raise ValueError("cohort requires nonempty calibration and test splits")
    return calibration, test


def external_predictions(path):
    entries = load_jsonl(path)
    index = {(entry["view"], entry["id"]): entry for entry in entries}
    if len(index) != len(entries):
        raise ValueError("duplicate external prediction IDs")

    def replay(rows, view):
        predictions, durations = [], []
        for row in rows:
            entry = index[view, row["id"]]
            if entry["sha256"] != request_packet(row, view)["sha256"]:
                raise ValueError("external prediction does not match the benchmark request")
            probabilities = entry["probabilities"]
            winners = {}
            for question in row["questions"]:
                identifier = question["id"]
                width = len(question.get("options", question.get("levels", [0, 1])))
                values = np.asarray(probabilities[identifier], dtype=float)
                if (values.shape != (width,) or not np.isfinite(values).all() or
                        (values < 0).any() or abs(float(values.sum()) - 1) > 1e-5):
                    raise ValueError(f"external probabilities do not align for {identifier}")
                winners[identifier] = int(values.argmax())
            predictions.append(Prediction(probabilities, winners))
            if "inference_ms" in entry:
                duration = float(entry["inference_ms"])
                if not np.isfinite(duration) or duration < 0:
                    raise ValueError("external inference_ms must be finite and nonnegative")
                durations.append(duration)
        timing = {}
        if durations and len(durations) == len(rows):
            timing["external_inference_ms"] = dict(zip(
                ("p50", "p95"), np.percentile(durations, [50, 95]).tolist(), strict=True,
            ))
        return predictions, timing

    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", type=Path, default=[])
    parser.add_argument("--requests-out", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--external-predictions", action="append", type=Path, default=[])
    parser.add_argument("--families", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--risk", type=float, default=0.05)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.checkpoint or args.requests_out or args.external_predictions) or min(
            args.families, args.batch_size, args.threads) < 1:
        parser.error("supply checkpoints, an export path or external predictions, and positive budgets")
    if not 0 < args.risk < 1:
        parser.error("--risk must be between zero and one")
    outputs = [args.output] + ([args.requests_out] if args.requests_out else [])
    all_paths = [*outputs, *args.checkpoint, *args.external_predictions]
    if args.cohort:
        all_paths.append(args.cohort)
    if len({path.resolve() for path in all_paths}) != len(all_paths):
        parser.error("input, prediction, report and export paths must be distinct")
    for paths in (args.checkpoint, args.external_predictions):
        if len({path.name for path in paths}) != len(paths):
            parser.error("checkpoint and external prediction names must be distinct within each group")
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    calibration, test = (load_cohort(args.cohort) if args.cohort else
                         tuple(fixtures(name, args.families) for name in ("calibration", "test")))
    view_names = COHORT_VIEWS if args.cohort else VIEWS
    report = {"fixture": args.cohort.name if args.cohort else "synthetic counterfactuals v1",
              "families_per_split": None if args.cohort else args.families,
              "cohort_sha256": hashlib.sha256(args.cohort.read_bytes()).hexdigest() if args.cohort else None,
              "groups": {"calibration": len({row["group"] for row in calibration}),
                         "test": len({row["group"] for row in test})},
              "batch_size": args.batch_size, "threads": args.threads, "platform": platform.platform(),
              "torch": torch.__version__, "device": str(device), "models": {},
              "external_reference": "Hindsight 0.8B requires weights and its runtime"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.requests_out:
        args.requests_out.parent.mkdir(parents=True, exist_ok=True)
        with args.requests_out.open("w", encoding="utf-8") as handle:
            for view in ("calibration", *view_names):
                for row in calibration if view == "calibration" else views(test, view):
                    handle.write(json.dumps(request_packet(row, view), ensure_ascii=False) + "\n")
    for path in args.checkpoint:
        with deny_network():
            loaded = load_any_checkpoint(path, device)
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        scorer = LocalScorer(loaded, device)
        result = {}
        for mode in ("native", "canonical"):
            scorer.canonical = mode == "canonical"
            for _ in range(3):
                scorer.run(test[:args.batch_size])
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            def run(rows, _view, scorer=scorer):
                return measure(scorer, rows, args.batch_size)

            result[mode] = evaluate_scorer(run, calibration, test, args.risk, view_names)
            result[mode]["process_peak_rss_mib"] = measure_rss_mb()
            result[mode]["cuda_peak_bytes"] = (torch.cuda.max_memory_allocated(device)
                                              if device.type == "cuda" else None)
        report["models"][path.name] = {"sha256": digest.hexdigest(), "config": loaded.config, **result}
        del loaded, scorer
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["external_models"] = {path.name: evaluate_scorer(
        external_predictions(path), calibration, test, args.risk, view_names)
        for path in args.external_predictions}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
