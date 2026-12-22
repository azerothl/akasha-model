"""Query-dependent mixing of independently retrieved fields and tuple evidence."""

import torch
from torch import nn
from torch.nn import functional as F

from .composition import independent


class PrimitiveMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[14.0, 1.0, 0.0, 0.0, 0.0]] * 5))
        self.mix = nn.Sequential(nn.Linear(15, 24), nn.GELU(), nn.Linear(24, 1))

    def fields(self, sim, labels, excluded=None):
        scores = (sim @ self.weight.T).transpose(1, 2)
        if excluded is not None:
            scores = scores.masked_fill(excluded[:, None], -1e4)
        values, index = scores.topk(16)
        fields = torch.arange(5, device=sim.device)
        votes = labels[index, fields[None, :, None]]
        margins = (values.softmax(2)[..., None] * votes).sum(2)
        return margins, votes, values

    def forward(self, sim, labels, options, lexical, excluded=None):
        margins, votes, values = self.fields(sim, labels, excluded)
        top = margins.topk(2).values
        features = torch.cat((top.flatten(1), values[:, :, 0] / 16), 1)
        ratio = self.mix(features).sigmoid()
        product = independent(margins, options)
        return torch.lerp(lexical, product, ratio), margins, votes


def retrieval_loss(result, y, targets):
    p, margins, _ = result
    field = F.nll_loss(margins.clamp_min(1e-8).log().flatten(0, 1), y.flatten())
    return F.nll_loss(p.clamp_min(1e-8).log(), targets) + field
