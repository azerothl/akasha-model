"""Verify optional evidence references against the original decision input."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable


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
