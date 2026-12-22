"""Experimental residual interactions over the three predicted NCM levels."""

import torch
from torch import nn
from torch.nn import functional as F


def filtered_evidence(model, b):
    c = model.filtered_context(b["features"][::5])
    c = c + model.project(model.sources(b["source"][::5]).sum(1))
    return c


def evidence(model, b):
    # The collator repeats both context tensors once per field in this path.
    x = model.encode(b)
    c = filtered_evidence(model, b)
    logits, codes = model.concept_logits(b, x, c.repeat_interleave(5, 0), 1)
    p = F.pad(logits.softmax(-1), (0, 5 - logits.shape[-1])).reshape(-1, 5, 5)
    z = torch.cat([v.softmax(-1) for v in codes], 1).reshape(-1, 5, 96)
    return p, z, c


class Interactions(nn.Module):
    """Residual field logits and a context-dependent weight for the joint prior."""

    def __init__(self):
        super().__init__()
        self.codes = nn.Sequential(nn.LayerNorm(101), nn.Linear(101, 32))
        self.state = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 32))
        self.position = nn.Parameter(torch.randn(5, 32) * 0.15)
        self.message = nn.Linear(32, 96)
        self.update = nn.Sequential(
            nn.Linear(64, 48), nn.GELU(), nn.Dropout(0.15), nn.Linear(48, 6)
        )
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, p, z, c):
        h = self.codes(torch.cat([p, z], -1)) + self.position + self.state(c)[:, None]
        q, k, v = self.message(h).chunk(3, -1)
        message = ((q @ k.transpose(1, 2)) / 32**0.5).softmax(-1) @ v
        out = self.update(torch.cat([h, message], -1))
        return out[:, :, :5], out[:, :, 5].mean(1, keepdim=True).tanh() * 0.2


def joint(d, p, delta, weight):
    unary = p.clamp_min(1e-12).log() + delta
    scores = unary[:, torch.arange(5, device=p.device), d.options].sum(-1) + weight * d.bias
    return scores, unary.masked_fill(p == 0, -1e4)


def predict_tuple(d, p, correction, weight, scale):
    delta, adjustment = correction
    scores, _ = joint(d, p, scale * delta, weight + scale * adjustment)
    mass, index = scores.softmax(-1).max(-1)
    return d.options[index], mass
