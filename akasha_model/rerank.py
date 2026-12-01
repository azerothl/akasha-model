"""Reorder a bounded list of passages with an optional local cross-encoder."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from .offline import MODEL_ABSENT_STATUS_EN, ModelAbsentError


@dataclass(frozen=True)
class Passage:
    id: str
    text: str


@dataclass(frozen=True)
class RankedPassage:
    id: str
    score: float | None
    rank: int


class CrossEncoder:
    """Local-only pair classifier adapter shared by the API and benchmarks."""

    def __init__(self, path, device, index, max_length=512, *, use_safetensors=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device, self.index, self.max_length = device, index, max_length
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=use_safetensors,
        ).to(device).eval()
        width = self.model.config.num_labels
        if width != 1 and not 0 <= self.index < width:
            raise ValueError("cross-encoder relevance label index is out of range")

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        with self._torch.inference_mode():
            batch = self.tokenizer(
                [query] * len(passages), list(passages), padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            )
            logits = self.model(**batch.to(self.device)).logits
            scores = logits[:, 0] if logits.shape[-1] == 1 else logits.softmax(-1)[:, self.index]
            return scores.tolist()


class LocalReranker:
    """Use first-stage order by default or score with an explicitly chosen checkpoint."""

    def __init__(
        self, checkpoint: str | Path | None = None, *, device: str = "cpu",
        max_candidates: int = 32, max_length: int = 512, positive_index: int = 1,
        fallback_to_input: bool = False,
    ) -> None:
        if type(max_candidates) is not int or not 1 <= max_candidates <= 255:
            raise ValueError("max_candidates must be an integer between 1 and 255")
        if type(max_length) is not int or max_length < 4:
            raise ValueError("max_length must leave room for pair special tokens")
        self.max_candidates = max_candidates
        self._model: CrossEncoder | None = None
        self.profile = "input"
        if checkpoint is None:
            return
        path = Path(checkpoint).expanduser()
        present = (path / "config.json").is_file() and any(
            (path / name).is_file() for name in ("model.safetensors", "model.safetensors.index.json")
        )
        if not present:
            if not fallback_to_input:
                raise ModelAbsentError(path, status=MODEL_ABSENT_STATUS_EN)
            self.profile = "input_fallback"
            return
        from .model import select_device

        self._model = CrossEncoder(
            path, select_device(device), positive_index, max_length, use_safetensors=True,
        )
        self.profile = "cross_encoder"

    def rank(self, query: str, candidates: Sequence[Passage]) -> list[RankedPassage]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be nonempty text")
        if len(candidates) > self.max_candidates:
            raise ValueError("candidate count exceeds max_candidates")
        ids = set()
        for item in candidates:
            if not isinstance(item.id, str) or not item.id.strip() or item.id in ids:
                raise ValueError("passage IDs must be unique nonempty strings")
            if not isinstance(item.text, str) or not item.text.strip():
                raise ValueError("passages must contain nonempty text")
            ids.add(item.id)
        if self._model is None or not candidates:
            return [RankedPassage(item.id, None, rank) for rank, item in enumerate(candidates, 1)]
        scores = self._model.score(query, [item.text for item in candidates])
        if len(scores) != len(candidates) or any(not isfinite(score) for score in scores):
            raise ValueError("reranker returned invalid scores")
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1])
        return [RankedPassage(item.id, score, rank) for rank, (item, score) in enumerate(ranked, 1)]
