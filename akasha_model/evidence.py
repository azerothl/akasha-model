"""Verify optional evidence references against the original decision input."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from itertools import islice
from typing import Any


@dataclass(frozen=True)
class JsonEvidence:
    """RFC 6901 pointer with the value expected at that path."""

    pointer: str
    value: Any


@dataclass(frozen=True)
class TextEvidence:
    """Half-open offsets in Python Unicode code points, with the exact quote."""

    start: int
    end: int
    quote: str


Evidence = JsonEvidence | TextEvidence


@dataclass(frozen=True)
class EvidenceRule:
    """Host-defined supporting sentences or JSON field values for one answer."""

    question_id: str
    answer: str
    sentences: tuple[str, ...] = ()
    fields: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for value in (self.question_id, self.answer, *self.sentences, *(key for key, _ in self.fields)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("evidence rules require non-empty IDs, answers and match text")


def verify_evidence(state: Any, evidence: JsonEvidence | TextEvidence) -> bool:
    """Confirm that a cited value exists. Its relevance is a caller decision."""
    if isinstance(evidence, TextEvidence):
        return (isinstance(state, str) and type(evidence.start) is int
                and type(evidence.end) is int
                and 0 <= evidence.start < evidence.end <= len(state)
                and state[evidence.start:evidence.end] == evidence.quote)
    if not isinstance(evidence, JsonEvidence):
        raise TypeError("expected JsonEvidence or TextEvidence")
    pointer = evidence.pointer
    if not isinstance(state, (dict, list)) or not isinstance(pointer, str):
        return False
    if pointer and (not pointer.startswith("/") or re.search(r"~(?![01])", pointer)):
        return False
    value = state
    for token in pointer[1:].split("/") if pointer else ():
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and re.fullmatch(r"0|[1-9][0-9]*", key):
            if len(key) > len(str(len(value))) or int(key) >= len(value):
                return False
            value = value[int(key)]
        else:
            return False
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False) == json.dumps(
            evidence.value, sort_keys=True, allow_nan=False,
        )
    except (TypeError, ValueError):
        return False


def verified_evidence(state: Any, references: Iterable[JsonEvidence | TextEvidence]) -> list[dict]:
    """Produce JSON-ready optional metadata for a host decision response."""
    return [{"kind": "json_pointer" if isinstance(ref, JsonEvidence) else "text_span", **asdict(ref)}
            for ref in references if verify_evidence(state, ref)]


def _sentence_key(text: str) -> str:
    return " ".join(text.strip().rstrip(".!?").casefold().split())


def _locate(state: Any, rules: tuple[EvidenceRule, ...]) -> Iterator[Evidence]:
    if not rules:
        return
    if isinstance(state, str):
        keys = {_sentence_key(text) for rule in rules for text in rule.sentences}
        for match in re.finditer(r"[^.!?\r\n]+[.!?]*", state):
            quote = match[0].strip()
            if quote and _sentence_key(quote) in keys:
                start = match.start() + len(match[0]) - len(match[0].lstrip())
                yield TextEvidence(start, start + len(quote), quote)
        return
    fields: dict[str, list[Any]] = {}
    for rule in rules:
        for key, value in rule.fields:
            fields.setdefault(key, []).append(value)
    if not fields:
        return
    stack = [("", state)]
    while stack:
        pointer, item = stack.pop()
        if isinstance(item, list):
            stack.extend((f"{pointer}/{index}", value)
                         for index, value in reversed(list(enumerate(item))))
        elif isinstance(item, dict):
            for key, value in item.items():
                escaped = key.replace("~", "~0").replace("/", "~1")
                path = f"{pointer}/{escaped}"
                for expected in fields.get(key, ()):
                    if verify_evidence(state, JsonEvidence(path, expected)):
                        yield JsonEvidence(path, value)
                        break
                if isinstance(value, (dict, list)):
                    stack.append((path, value))


def locate_evidence(
    state: Any, rules: tuple[EvidenceRule, ...],
    *, allow: Callable[[Evidence], bool] | None = None,
) -> list[dict]:
    """Return up to three exact references permitted by the caller."""
    matches = (ref for ref in _locate(state, rules) if allow is None or allow(ref))
    return verified_evidence(state, islice(matches, 3))
