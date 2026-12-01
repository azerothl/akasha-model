"""Score exported gate requests with a local Hindsight DecisionModel checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

from benchmark_typed_gate import load_jsonl

from akasha_model.offline import deny_network
from akasha_model.primitives import OptionSpec


def hindsight_request(packet):
    questions = {}
    for question in packet["questions"]:
        kind = question["type"]
        entry = {"type": kind, "instructions": question["instructions"]}
        if kind == "choice":
            options = [OptionSpec(option) if isinstance(option, str) else OptionSpec(**option)
                       for option in question["options"]]
            entry["criteria"] = {option.name: option.model_text() for option in options}
        elif kind == "score":
            entry["criteria"] = [level["description"] if isinstance(level, dict) else level
                                 for level in question["levels"]]
        elif kind == "noul" and (criteria := question.get("criteria")):
            entry["instructions"] += f" True: {criteria['true']} False: {criteria['false']}"
        questions[question["id"]] = entry
    return {"state": packet["context"], "questions": questions}


def prediction_row(packet, answer):
    request = hindsight_request(packet)
    started = perf_counter()
    answers = answer(request)["answers"]
    duration = (perf_counter() - started) * 1000
    probabilities = {}
    for identifier, question in request["questions"].items():
        result = answers[identifier]
        kind = question["type"]
        if result["type"] != kind:
            raise ValueError(f"Hindsight response type differs for {identifier}")
        if kind == "noul":
            p = float(result["noul"])
            values = [1 - p, p]
        else:
            criteria = question["criteria"]
            keys = criteria if kind == "choice" else (str(i) for i in range(len(criteria)))
            values = [float(result["probabilities"][key]) for key in keys]
        if any(not math.isfinite(p) or p < 0 or p > 1 for p in values) or abs(sum(values) - 1) > 1e-5:
            raise ValueError(f"Hindsight response probabilities do not align for {identifier}")
        probabilities[identifier] = values
    return {**{field: packet[field] for field in ("id", "view", "sha256")},
            "probabilities": probabilities, "inference_ms": duration}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not (args.model / "config.json").is_file() or args.output.exists():
        parser.error("a local model snapshot and a new output file are required")
    packets = load_jsonl(args.requests)
    if not packets:
        parser.error("export at least one benchmark request")
    from hindsight_decision import DecisionModel

    with deny_network():
        model = DecisionModel.from_pretrained(str(args.model.resolve()), device=args.device)
        model.answer(hindsight_request(packets[0]))  # Warm up before timing.
        predictions = [prediction_row(packet, model.answer) for packet in packets]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
