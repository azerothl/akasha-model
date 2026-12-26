"""Residual action codes, recurrent corrections and iterative field prediction."""

import torch
from torch import nn
from torch.nn import functional as F

from .horizon import Codebook, Direct


class ResidualCodes(nn.Module):
    def __init__(self):
        super().__init__()
        self.levels = nn.ModuleList(Codebook() for _ in range(2))
        self.mix = nn.Linear(32, 1)

    def forward(self, x):
        unit = F.normalize(x, dim=-1)
        approx = torch.zeros_like(unit)
        cost = unit.new_zeros(())
        ids = []
        for book in self.levels:
            residual = unit - approx.detach()
            direction, loss, index = book(residual)
            scores = F.normalize(residual, dim=-1) @ F.normalize(book.codes, dim=-1).T
            usage = (scores * 12).softmax(-1).flatten(0, 1).mean(0)
            cost = cost + loss + 0.02 * (usage * (usage * len(usage)).clamp_min(1e-8).log()).sum()
            length = (residual * direction).sum(-1, keepdim=True).clamp_min(0)
            approx = approx + length * direction
            ids.append(index)
        return torch.lerp(unit, approx, self.mix(x).sigmoid()), cost, torch.stack(ids)


class HybridWorld(Direct):
    def __init__(self, quantize=False):
        super().__init__()
        self.update = nn.Sequential(nn.Linear(42, 64), nn.GELU(), nn.Linear(64, 10))
        self.fusion = nn.Sequential(nn.Linear(30, 32), nn.GELU(), nn.Linear(32, 10))
        if quantize:
            self.vocab = ResidualCodes()

    def forecast(self, h, code):
        direct = super().forecast(h, code)
        current = h
        states = []
        for i, action in enumerate(code.unbind(1), 1):
            current = current + self.update(torch.cat((current / 10, action), -1))
            if i in (1, 2, 4, 8):
                states.append(current)
        recurrent = torch.stack(states, 1)
        gap = direct - recurrent
        weights = self.fusion(torch.cat((direct / 10, recurrent / 10, gap.abs()), 2)).sigmoid()
        return torch.lerp(recurrent, direct, weights)
