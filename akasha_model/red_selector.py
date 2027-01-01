"""Experimental, read-only joint evidence selection for RED.

The host owns admissibility, observation freshness and Path A. This module
never reads memory, grants permissions, modifies evidence or dispatches tools.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from .primitives import ChoiceQuestion, DecisionRequest, OptionSpec

MAX_CANDIDATES = 6
MAX_PROOFS = 2


@dataclass(frozen=True)
class Candidate:
    id: str
    excerpt: str


@dataclass(frozen=True)
class Selection:
    ids: tuple[str, ...]
    probability: float | None
    input_tokens: int | None = None
    reason: str = "selected"


def menu(query: str, candidates: Sequence[Candidate]):
    """Enumerate finite joint bundles, never generate source identifiers."""
    if not query.strip() or not 1 <= len(candidates) <= MAX_CANDIDATES:
        raise ValueError("invalid query or candidate count")
    if len({c.id for c in candidates}) != len(candidates):
        raise ValueError("duplicate candidate")
    if any(not c.id.strip() or not c.excerpt.strip() for c in candidates):
        raise ValueError("empty candidate")
    labels = "ABCDEF"[:len(candidates)]
    options: dict[str, tuple[str, ...]] = {"none": ()}
    for size in range(1, min(MAX_PROOFS, len(candidates)) + 1):
        for indexes in combinations(range(len(candidates)), size):
            options["+".join(labels[i] for i in indexes)] = tuple(candidates[i].id for i in indexes)
    state = query + "\n" + "\n".join(
        f"{label}: {candidate.excerpt}" for label, candidate in zip(labels, candidates, strict=True)
    )
    request = DecisionRequest(state, (ChoiceQuestion(
        "proofs", "Select sufficient evidence together, or none if missing.",
        tuple(OptionSpec(name) for name in options), insufficient_context="none",
    ),))
    return request, options


def select(
    query: str, candidates: Sequence[Candidate], *,
    predict: Callable[[DecisionRequest], tuple[dict[str, Any], int | None]],
    allowed: Callable[[str], bool],
) -> Selection:
    """Fail closed on a malformed output or an admission change."""
    admitted = tuple(candidate for candidate in candidates if allowed(candidate.id) is True)
    if not admitted:
        return Selection((), None, 0, "no_admissible_evidence")
    request, options = menu(query, admitted)
    answers, count = predict(request)
    answer = answers.get("proofs", {}) if isinstance(answers, dict) else {}
    probabilities = answer.get("probabilities") if isinstance(answer, dict) else None
    if not isinstance(probabilities, dict) or set(probabilities) != set(options):
        return Selection((), None, count, "invalid_distribution")
    if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
           for p in probabilities.values()) or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5):
        return Selection((), None, count, "invalid_distribution")
    key = max(options, key=probabilities.__getitem__)
    if key == "none":
        return Selection((), float(probabilities[key]), count, "model_abstained")
    if answer.get("value") != key or answer.get("status", "selected") != "selected":
        return Selection((), None, count, "invalid_selection")
    if not all(allowed(item) is True for item in options[key]):
        return Selection((), None, count, "admission_changed")
    return Selection(options[key], float(probabilities[key]), count)


class MaskEvidenceSelector:
    """Use a real local Tiny MASK checkpoint; reject silently truncated inputs."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        # Keep importing this module safe on Path A without torch.
        from ._scoring import LocalScorer
        from .checkpoints import ARCH_MASK, inspect_payload, load_any_checkpoint, load_checkpoint_payload
        from .model import select_device

        path = Path(checkpoint).resolve(strict=True)
        payload = load_checkpoint_payload(path)
        if inspect_payload(payload).architecture != ARCH_MASK or payload["config"].get("encoder", "tiny") != "tiny":
            raise ValueError("RED v1 requires a local Tiny MASK checkpoint")
        del payload
        selected = select_device(device)
        self.scorer = LocalScorer(load_any_checkpoint(path, selected), selected)

    def predict(self, request: DecisionRequest):
        import torch

        from ._scoring import sync
        from .inference import _answers, _encode_request

        with torch.inference_mode():
            batch, examples, orders = self.scorer.pack([_encode_request(request)])
            budget = batch["token_budget"]
            if bool(((budget[:, 0] != budget[:, 1]) | (budget[:, 2] != budget[:, 3])).any()):
                raise ValueError("RED checkpoint truncated state/options; use a larger context checkpoint")
            count = int(batch["attention_mask"].sum())
            batch = self.scorer.to_device(batch)
            output = self.scorer.forward(batch)
            sync(self.scorer.device)
            result = self.scorer.unpack(output, batch, examples, orders)[0]
            return _answers(request, result, None), count
