"""Infer a masked speaker from free text and select the most recent customer turn."""

import re
from dataclasses import dataclass
from zlib import crc32

import numpy as np

from .editions import EditionRanker

BINS = 4096
STRIP = re.compile(r"https?://\S+|@\w+|\^\w+\s*$|\d+", re.I)
TOKEN = re.compile(r"[a-z']{2,}|[!?]", re.I)


def indices(text):
    """Fixed hashing without retaining handles, links, numbers or a vocabulary."""
    tokens = TOKEN.findall(STRIP.sub(" ", text).casefold())[:48]
    words = tokens + [a + " " + b for a, b in zip(tokens, tokens[1:], strict=False)]
    return sorted({1 + crc32(s.encode()) % BINS for s in words})


@dataclass
class Speaker:
    weights: np.ndarray

    @classmethod
    def fit(cls, examples):
        import torch
        from torch.nn import functional as F

        bags, labels = zip(*examples, strict=True)
        sizes = np.array([len(row) for row in bags])
        offsets = torch.as_tensor(np.cumsum(sizes) - sizes, dtype=torch.long)
        ids = torch.tensor([j for row in bags for j in row], dtype=torch.long)
        y = torch.tensor(labels, dtype=torch.float64)
        w = torch.zeros(BINS + 1, 1, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([w], max_iter=40, line_search_fn="strong_wolfe")

        def step():
            optimizer.zero_grad()
            scores = F.embedding_bag(ids, w, offsets, mode="sum").flatten() + w[0, 0]
            loss = (
                F.binary_cross_entropy_with_logits(scores, y, reduction="sum")
                + 2 * w.square().sum()
            )
            loss.backward()
            return loss

        optimizer.step(step)
        return cls(w.detach().flatten().numpy())

    def confidence(self, bag):
        logit = self.weights[0] + self.weights[bag].sum()
        return 1 / (1 + np.exp(-np.clip(logit, -30, 30)))

    def select(self, messages):
        """Return the index of the last likely customer, or None for unresolved ties."""
        explicit = any("timestamp" in msg for msg in messages)
        choices = []
        for i, msg in enumerate(messages):
            ts = msg.get("timestamp") if explicit else i
            if not isinstance(ts, (int, float)) or not np.isfinite(ts):
                return None
            role = msg.get("role")
            if role in ("customer", "agent"):
                customer = role == "customer"
            else:
                customer = self.confidence(indices(msg["text"])) >= 0.5
            if customer:
                choices.append((ts, i))
        choices.sort()
        if not choices or (len(choices) > 1 and choices[-1][0] == choices[-2][0]):
            return None
        return choices[-1][1]


@dataclass
class Provenance:
    editions: EditionRanker
    speaker: Speaker

    def filter(self, row):
        selected = self.editions.filter(row)
        c = selected["context"]
        messages = c.get("thread")
        if not messages:
            return selected
        winner = self.speaker.select(messages)
        if winner is None or winner == len(messages) - 1:
            return selected
        # The typed encoder reads the first and last text. Retain the source objects.
        return dict(selected, context=dict(c, thread=messages[: winner + 1]))
