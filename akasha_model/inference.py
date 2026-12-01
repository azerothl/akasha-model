"""Local batch inference for the three typed decision primitives."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import islice
from math import isfinite
from pathlib import Path
from threading import RLock
from typing import Any

from ._scoring import LocalScorer, Prediction
from .checkpoints import ARCH_BYTE_MULTITASK, CheckpointFormatError, load_any_checkpoint
from .evidence import Evidence, EvidenceRule, locate_evidence
from .model import select_device
from .offline import ModelAbsentError, resolve_local_checkpoint
from .primitives import (
    ChoiceQuestion,
    DecisionRequest,
    NoulQuestion,
    OptionSpec,
    ScoreLevel,
    ScoreQuestion,
    choice_result,
    score_result,
)


def _object(value: Any) -> dict:
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _list(value: Any) -> list:
    if not isinstance(value, list):
        raise ValueError("expected a JSON array")
    return value


def _decode_option(value):
    if isinstance(value, str):
        return OptionSpec(value)
    spec = _object(value)
    description = spec.get("description", "")
    if not isinstance(description, str):
        raise ValueError("option description must be text")
    return OptionSpec(
        spec["name"], description, tuple(_list(spec.get("not_for", []))),
        tuple(_list(spec.get("examples", []))),
    )


def decision_request_from_dict(payload: dict) -> DecisionRequest:
    """Parse the same label-free request used by the JSONL command."""
    data = _object(payload)
    questions = []
    for raw in _list(data["questions"]):
        question = _object(raw)
        qid, instructions = question["id"], question["instructions"]
        kind = question["type"]
        if kind == "choice":
            questions.append(ChoiceQuestion(
                qid, instructions, tuple(_decode_option(item) for item in _list(question["options"])),
                no_candidate=question.get("no_candidate"),
                insufficient_context=question.get("insufficient_context"),
            ))
        elif kind == "score":
            levels = tuple(ScoreLevel(item if isinstance(item, str) else _object(item)["description"])
                           for item in _list(question["levels"]))
            questions.append(ScoreQuestion(qid, instructions, levels))
        elif kind == "noul":
            criteria = question.get("criteria")
            pair = None if criteria is None else (_object(criteria)["true"], criteria["false"])
            questions.append(NoulQuestion(qid, instructions, criteria=pair))
        else:
            raise ValueError("question type must be choice, score or noul")
    rules = []
    for raw in _list(data.get("evidence_rules", [])):
        rule = _object(raw)
        rules.append(EvidenceRule(
            rule["question_id"], rule["answer"], tuple(_list(rule.get("sentences", []))),
            tuple(_object(rule.get("fields", {})).items()),
        ))
    return DecisionRequest(data["context"], tuple(questions), tuple(rules))


def _encode_request(request: DecisionRequest) -> dict:
    questions = []
    for question in request.questions:
        # Training collators require an index. The placeholder is never used for inference.
        data: dict[str, Any] = {
            "id": question.question_id, "type": question.primitive,
            "instructions": question.instructions, "label": 0,
        }
        if isinstance(question, ChoiceQuestion):
            data["options"] = [{"name": option.name, "description": option.description,
                                "not_for": option.not_for, "examples": option.examples}
                               for option in question.options]
        elif isinstance(question, ScoreQuestion):
            data["levels"] = [level.description for level in question.levels]
        elif question.criteria is not None:
            data["criteria"] = {"true": question.criteria[0], "false": question.criteria[1]}
        questions.append(data)
    return {"context": request.state, "questions": questions}


def _answers(
    request: DecisionRequest, prediction: Prediction, allow_evidence: Callable[[Evidence], bool] | None,
) -> dict[str, dict]:
    result = {}
    for question in request.questions:
        qid = question.question_id
        probabilities = prediction.probabilities[qid]
        if any(not isfinite(probability) for probability in probabilities):
            raise ValueError(f"question {qid!r} produced a non-finite probability")
        winner = prediction.winners[qid]
        answer: dict[str, Any] = {"type": question.primitive}
        if isinstance(question, ChoiceQuestion):
            named = dict(zip((item.name for item in question.options), probabilities, strict=True))
            confidence = choice_result(question, named).confidence
            key = question.options[winner].name
            answer.update(probabilities=named, value=key, confidence=confidence)
            if question.no_candidate is not None or question.insufficient_context is not None:
                status = "selected"
                if key == question.no_candidate:
                    status = "no_candidate"
                elif key == question.insufficient_context:
                    status = "insufficient_context"
                answer.update(status=status, value=key if status == "selected" else None)
        elif isinstance(question, ScoreQuestion):
            score = score_result(question, dict(enumerate(probabilities)))
            key = str(winner)
            answer.update(probabilities={str(i): p for i, p in enumerate(probabilities)},
                          levels=[level.description for level in question.levels],
                          value=score.score, confidence=score.confidence)
        else:
            key = str(bool(winner)).lower()
            answer.update(probabilities=dict(zip(("false", "true"), probabilities, strict=True)),
                          value=bool(winner))
        rules = tuple(rule for rule in request.evidence_rules if rule.question_id == qid)
        if rules:
            answer["evidence"] = locate_evidence(
                request.state, tuple(rule for rule in rules if rule.answer == key), allow=allow_evidence,
            )
        result[qid] = answer
    return result


def _state_key(state: Any) -> bytes:
    return hashlib.sha256(json.dumps(state, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).digest()


@dataclass(frozen=True)
class PreparedState:
    """An opaque, instance-local handle to a reusable state encoding."""

    _owner: object = field(repr=False)
    _key: bytes = field(repr=False)
    _entry: object = field(repr=False)


class DecisionScorer:
    """Evaluate existing byte or MASK checkpoints without dispatching tools."""

    def __init__(
        self, checkpoint: str | Path, *, device: str = "cpu", canonical_choice: bool = False,
        cache_bytes: int = 0, allow_evidence: Callable[[Evidence], bool] | None = None,
    ) -> None:
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise ValueError("cache_bytes must be a nonnegative integer")
        selected = select_device(device)
        checkpoint = resolve_local_checkpoint(checkpoint)
        loaded = load_any_checkpoint(checkpoint, selected)
        self._scorer = LocalScorer(loaded, selected, canonical_choice)
        self._allow_evidence = allow_evidence
        self._owner = object()
        self._cache: OrderedDict[bytes, tuple[Any, int, object]] = OrderedDict()
        self._cache_limit = cache_bytes
        self._cache_size = 0
        self._lock = RLock()

    @property
    def cached_tensor_bytes(self) -> int:
        with self._lock:
            return self._cache_size

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cache_size = 0

    def prepare_state(self, state: str | dict | list) -> PreparedState:
        if self._scorer.loaded.architecture != ARCH_BYTE_MULTITASK:
            raise ValueError("this checkpoint requires full state per question")
        if not self._cache_limit:
            raise ValueError("set cache_bytes to enable prepared states")
        if not isinstance(state, (str, dict, list)) or (isinstance(state, str) and not state.strip()):
            raise ValueError("state must be nonempty text, a JSON object or a JSON array")
        key = _state_key(state)
        with self._lock:
            if key not in self._cache:
                encoded = self._scorer.encode_state(state)
                size = sum(tensor.numel() * tensor.element_size()
                           for tensor in encoded if tensor is not None)
                if size > self._cache_limit:
                    raise ValueError("prepared state exceeds cache_bytes")
                while self._cache_size + size > self._cache_limit:
                    _, (_, evicted, _) = self._cache.popitem(last=False)
                    self._cache_size -= evicted
                self._cache[key] = (encoded, size, object())
                self._cache_size += size
            self._cache.move_to_end(key)
            return PreparedState(self._owner, key, self._cache[key][2])

    def predict_many(self, requests: Sequence[DecisionRequest]) -> list[dict[str, dict]]:
        if not requests:
            return []
        rows = [_encode_request(request) for request in requests]
        predictions = self._scorer.predict(rows)
        return [_answers(request, prediction, self._allow_evidence)
                for request, prediction in zip(requests, predictions, strict=True)]

    def predict(
        self, request: DecisionRequest, *, prepared: PreparedState | None = None,
    ) -> dict[str, dict]:
        if prepared is None:
            return self.predict_many([request])[0]
        if prepared._owner is not self._owner or prepared._key != _state_key(request.state):
            raise ValueError("prepared state does not match this scorer and request")
        with self._lock:
            cached = self._cache.get(prepared._key)
            if cached is None or cached[2] is not prepared._entry:
                raise ValueError("prepared state has been evicted or cleared")
            self._cache.move_to_end(prepared._key)
        predictions = self._scorer.predict([_encode_request(request)], encoded=cached[0])
        return _answers(request, predictions[0], self._allow_evidence)


def _predict_lines(scorer: DecisionScorer, lines: Iterable[str], batch_size: int):
    numbered = enumerate(lines, 1)
    while chunk := list(islice(numbered, batch_size)):
        valid = []
        results = {}
        for line, text in chunk:
            if not text.strip():
                continue
            try:
                valid.append((line, decision_request_from_dict(json.loads(text, parse_constant=_bad_constant))))
            except (TypeError, KeyError, ValueError) as exc:
                results[line] = {"error": str(exc)}
        if valid:
            try:
                responses = scorer.predict_many([request for _, request in valid])
                results.update((line, {"answers": answers})
                               for (line, _), answers in zip(valid, responses, strict=True))
            except (TypeError, ValueError):
                # A checkpoint-specific packing limit can reject a single request.
                for line, request in valid:
                    try:
                        results[line] = {"answers": scorer.predict(request)}
                    except (TypeError, ValueError) as exc:
                        results[line] = {"error": str(exc)}
        for line, response in sorted(results.items()):
            yield {"line": line, **response}


def _bad_constant(value: str) -> None:
    raise ValueError(f"{value} is not valid JSON")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--input", type=Path, help="JSONL file (standard input by default)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--canonical-choice", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= 128:
        parser.error("--batch-size must be between 1 and 128")
    try:
        scorer = DecisionScorer(args.checkpoint, device=args.device,
                                canonical_choice=args.canonical_choice)
    except (CheckpointFormatError, ModelAbsentError, ValueError) as exc:
        parser.error(str(exc))
    with args.input.open(encoding="utf-8") if args.input else nullcontext(sys.stdin) as handle:
        for response in _predict_lines(scorer, handle, args.batch_size):
            print(json.dumps(response, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
