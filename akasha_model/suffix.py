"""Conditional predictions of later fields for every joint hypothesis."""

import torch
from torch import nn
from torch.nn import functional as F


class Suffix(nn.Module):
    def __init__(self, options):
        super().__init__()
        self.register_buffer("options", options.clone())
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("mask", torch.tril(torch.ones(5, 5), diagonal=-1))
        self.register_buffer("cached", torch.zeros(len(options), 5, 24))
        self.prefix = nn.Parameter(torch.randn(5, 5, 24) * 0.15)
        self.encode = nn.Sequential(nn.LayerNorm(133), nn.Linear(133, 24), nn.GELU())
        self.read = nn.Linear(24, 5)
        self.register_buffer("valid", F.one_hot(options, 5).any(0))

    def histories(self, y):
        codes = self.prefix[torch.arange(5, device=y.device), y]
        return self.mask @ codes

    def context(self, p, z, c):
        return self.encode(torch.cat((p, z, c[:, None].expand(-1, 5, -1)), 2))

    def logits(self, h, prefix):
        return self.read((h + prefix).tanh()).masked_fill(~self.valid, -1e4)

    @torch.no_grad()
    def freeze(self):
        self.cached.copy_(self.histories(self.options))
        return self.eval()

    def forward(self, p, z, c, prior):
        h = self.context(p, z, c)[:, None]
        # Isolate compatibility by subtracting the empty-history log score.
        marginal = self.logits(h, 0.0).log_softmax(-1)
        forecast = self.logits(h, self.cached).log_softmax(-1)
        delta = (forecast - marginal).gather(
            3, self.options[None, :, :, None].expand(len(p), -1, -1, 1)
        )
        return prior + self.scale * delta.sum((2, 3))
