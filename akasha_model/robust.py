"""Context features and option-local positions for continuous Tiny models."""

import re
from zlib import crc32

import torch
from torch import nn

from .sequence import serialize_state

BUCKETS = 4096
TOKENS = 384


def features(state):
    # Include the tail even when the MASK sequence clips the context.
    words = re.findall(r"\w+|[^\s\w]", serialize_state(state).casefold())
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
    def __init__(self, width):
        super().__init__()
        self.words = nn.Embedding(BUCKETS, width, padding_idx=0)
        self.context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.keys = nn.Linear(16, width)
        self.mix = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
        )

    def forward(self, x, b):
        context = self.context(self.words(b["features"]).sum(1))[:, None]
        options = self.keys(b["keys"])
        return x + options + self.mix(x + options + context) + context


def consistency(logits, b):
    p = torch.zeros_like(logits).scatter(1, b["option_order"], logits.softmax(-1))
    a, c = p.reshape(-1, 2, p.size(-1)).unbind(1)
    return (a - c).square().sum(-1).mean()
