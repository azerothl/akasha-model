"""Context features and option-local positions for continuous Tiny models."""

import re
from zlib import crc32

import torch
from torch import nn

from .sequence import serialize_state

BUCKETS = 4096
TOKENS = 384


def features(state, *, bind=False):
    # Include the tail even when the MASK sequence clips the context.
    # Preserve the role of flat metadata values. Structured JSON keeps its encoding.
    pattern = (
        r'\w+="(?:[^"\\]|\\.)*"|\w+=\w+|\w+|[^\s\w]'
        if bind and isinstance(state, str)
        else r"\w+|[^\s\w]"
    )
    words = re.findall(pattern, serialize_state(state).casefold())
    terms = words + [a + " " + b for a, b in zip(words, words[1:], strict=False)]
    if len(terms) > TOKENS:
        terms = (
            words[: TOKENS // 4]
            + words[-TOKENS // 4 :]
            + terms[len(words) : len(words) + TOKENS // 4]
            + terms[-TOKENS // 4 :]
        )
    ids = [1 + crc32(t.encode()) % (BUCKETS - 1) for t in terms]
    return torch.tensor(ids + [0] * (TOKENS - len(ids)), dtype=torch.long)


def local_positions(ids):
    # All option spans start at the same learned origin. ByteToken 3 is MASK.
    pos = torch.arange(ids.size(1), device=ids.device)[None, :]
    starts = torch.where(ids == 3, pos, 0).cummax(1).values
    schema = (ids == 2).long().cumsum(1)
    return torch.where(schema == 1, pos - starts, pos)


class ContextResidual(nn.Module):
    def __init__(self, width, *, filtered=False):
        super().__init__()
        self.words = nn.Embedding(BUCKETS, width, padding_idx=0)
        if filtered:
            self.gate = nn.Embedding(BUCKETS, 1, padding_idx=0)
            nn.init.zeros_(self.gate.weight)
            self.relevance = nn.Linear(width, 1)
        self.context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.keys = nn.Linear(16, width)
        self.mix = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
        )

    @torch.no_grad()
    def fit_prior(self, states, *, bind=False):
        # Rare terms start suppressed. Gradients refine both the prior and the shared projection.
        counts = torch.zeros(BUCKETS)
        for state in states:
            counts[features(state, bind=bind).unique()] += 1
        counts[0] = 0
        self.gate.weight[:, 0].copy_((counts + 0.02).log() - 1.5)

    def forward(self, x, b):
        words = self.words(b["features"])
        if hasattr(self, "gate"):
            words = words * torch.sigmoid(self.gate(b["features"]) + self.relevance(words))
        context = self.context(words.sum(1))[:, None]
        options = self.keys(b["keys"])
        return x + options + self.mix(x + options + context) + context


def consistency(logits, b):
    p = torch.zeros_like(logits).scatter(1, b["option_order"], logits.softmax(-1))
    a, c = p.reshape(-1, 2, p.size(-1)).unbind(1)
    return (a - c).square().sum(-1).mean()
