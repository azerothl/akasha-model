"""Opt-in request canonicalization for typed Choice scoring."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
from typing import Any, Sequence


@dataclass(frozen=True)
class ChoiceOrder:
    """Index mapping from canonical option positions to caller positions."""

    indices: tuple[int, ...]

    def restore(self, probabilities: Sequence[float]) -> tuple[list[float], int]:
        """Return probabilities in caller order and the winner in that order."""
        if (len(probabilities) != len(self.indices) or any(
                not isfinite(value) or value < 0 for value in probabilities)
                or not isclose(sum(probabilities), 1.0, abs_tol=1e-6)):
            raise ValueError("Choice probabilities must align and sum to one")
        result = [0.0] * len(self.indices)
        for index, probability in zip(self.indices, probabilities):
            result[index] = float(probability)
        winner = max(range(len(self.indices)), key=probabilities.__getitem__)
        return result, self.indices[winner]


def canonicalize_choice(question: dict[str, Any]) -> tuple[dict[str, Any], ChoiceOrder]:
    """Sort by the typed option name, preserving descriptions and target identity."""
    if question.get("type") != "choice":
        raise ValueError("canonicalize_choice only accepts a choice question")
    options = question["options"]
    specs = question.get("option_specs")
    source = options if specs is None else specs
    names = [item if isinstance(item, str) else item["name"] for item in source]
    if len(names) != len(options) or len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Choice needs aligned unique option names")
    indices = tuple(sorted(range(len(names)), key=names.__getitem__))
    result = {**question, "options": [options[index] for index in indices]}
    if specs is not None:
        result["option_specs"] = [specs[index] for index in indices]
    if "label" in question:
        result["label"] = indices.index(question["label"])
    targets = question.get("target")
    if targets is not None:
        if len(targets) != len(indices):
            raise ValueError("Choice target must align with its options")
        result["target"] = [targets[index] for index in indices]
    return result, ChoiceOrder(indices)
