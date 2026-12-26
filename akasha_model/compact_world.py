"""Experimental native clause encoder and isolated prediction adapters."""

import torch
from torch import nn
from torch.nn import functional as F

from .case_world import returns
from .semantic_world import SharedWorld, permitted


def grams(text, width=64):
    data = b"^" + text.casefold().encode() + b"$"
    ids = [
        1 + (a * 65536 + b * 256 + c) % 4095
        for a, b, c in zip(data, data[1:], data[2:], strict=False)
    ]
    if not ids or len(ids) > width:
        raise ValueError("invalid clause length")
    return ids + [0] * (width - len(ids))


class ClauseEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(4096, 48, padding_idx=0)
        self.project = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 384))

    def forward(self, ids):
        return F.normalize(self.project(self.table(ids).sum(-2)), dim=-1)


class SplitWorld(SharedWorld):
    def __init__(self, tasks):
        super().__init__(tasks)
        self.encoder = ClauseEncoder()
        self.dynamics = nn.Linear(10, 10)
        self.propose = nn.Linear(10, 16)
        nn.init.zeros_(self.dynamics.weight)
        nn.init.zeros_(self.dynamics.bias)

    def isolate(self):
        # Both routes use the same frozen trunk. Only the decision branch updates native and heads.
        self.case.encode.requires_grad_(False)
        self.encoder.requires_grad_(False)
        for head in self.heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def state(self, clauses, context):
        h = super().state(self.encoder(clauses), context)
        return h + self.dynamics(h)

    def score(self, task, z, c, prior, options):
        residual = super().score(task, z, c, prior, options) - prior
        return prior + 0.1 * residual

    def route(self, h, flags, plans):
        logits = self.propose(h)
        valid = permitted(flags, plans)
        uncertainty = torch.maximum(
            1 - logits.softmax(1).amax(1),
            2 * self.flags(h).sigmoid().sub(0.5).abs().neg().add(0.5).amax(1),
        )
        veto = ~valid.gather(1, logits.argmax(1, keepdim=True)).flatten()
        budget = torch.where(uncertainty < 0.05, 0, torch.where(uncertainty < 0.2, 2, 4))
        budget = torch.where(veto | (uncertainty >= 0.5), 16, budget)
        return logits.masked_fill(~valid, -torch.inf), budget

    def simulate(self, h, rank, plans, k):
        ids = rank.topk(k).indices
        forecast = self.predict(h.repeat_interleave(k, 0), plans[ids.flatten()])
        values = returns(forecast.sigmoid().reshape(len(h), k, 2, 6))
        values = values.masked_fill(~rank.gather(1, ids).isfinite(), -torch.inf)
        return ids.gather(1, values.argmax(1, keepdim=True)).flatten()
