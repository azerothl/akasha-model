"""Discrete or continuous action codes and direct multi-step state forecasts."""

import torch
from torch import nn
from torch.nn import functional as F


class Codebook(nn.Module):
    def __init__(self, width=32, size=128):
        super().__init__()
        self.codes = nn.Parameter(torch.randn(size, width))

    def forward(self, x):
        unit = F.normalize(x, dim=-1)
        table = F.normalize(self.codes, dim=-1)
        index = (unit @ table.T).argmax(-1)
        nearest = table[index]
        cost = F.mse_loss(nearest, unit.detach()) + 0.25 * F.mse_loss(unit, nearest.detach())
        return unit + (nearest - unit).detach(), cost, index


class Direct(nn.Module):
    """Read action prefixes at horizons 1, 2, 4 and 8 without feeding back heights."""

    def __init__(self, discrete=False):
        super().__init__()
        self.action = nn.Sequential(nn.Linear(21, 64), nn.GELU(), nn.Linear(64, 32))
        self.vocab = Codebook() if discrete else None
        self.encode = nn.Linear(42, 96)
        self.position = nn.Parameter(torch.randn(8, 96) * 0.1)
        self.read = nn.Sequential(nn.Linear(58, 96), nn.GELU(), nn.Linear(96, 10))
        self.policy = nn.Linear(17, 10)
        self.register_buffer("horizons", torch.tensor([0, 1, 3, 7]), persistent=False)

    def forward(self, h, actions, pieces):
        x = torch.cat(
            [F.one_hot(a, n) for a, n in zip(actions.unbind(2), (7, 10, 4), strict=True)], -1
        ).float()
        code = self.action(x)
        if self.vocab is None:
            code, cost, index = F.normalize(code, dim=-1), h.new_zeros(()), None
        else:
            code, cost, index = self.vocab(code)
        pred = self.forecast(h, code)
        return pred, self.policy(torch.cat((pred / 10, F.one_hot(pieces, 7)), 2)), cost, index

    def forecast(self, h, code):
        base = (h / 10)[:, None].expand(-1, 8, -1)
        value, gate = (self.encode(torch.cat((code, base), 2)) + self.position).chunk(2, -1)
        state = (gate.sigmoid() * value.tanh()).cumsum(1)
        return h[:, None] + self.read(torch.cat((state, base), 2).index_select(1, self.horizons))
