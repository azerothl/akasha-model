"""Parallel latent prefix updates over a five-field decision."""

import torch
from torch import nn
from torch.nn import functional as F


class Transition(nn.Module):
    """Predict the remaining decision state at every prefix without gold inputs."""

    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.GELU())
        self.pos = nn.Parameter(torch.randn(5, 48) * 0.1)
        self.step = nn.Linear(48, 96)
        self.read = nn.Sequential(nn.Linear(96, 48), nn.GELU(), nn.Linear(48, 31))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def latent(self, x):
        h = self.encode(x) + self.pos
        update, gate = self.step(h).chunk(2, -1)
        state = (update.tanh() * gate.sigmoid()).cumsum(1)
        return h, state

    def forward(self, x, prior, options):
        h, state = self.latent(x)
        out = self.read(torch.cat((state, h), -1))
        delta = out[:, :, :5]
        scores = prior + delta[:, torch.arange(5, device=x.device), options].sum(-1)
        return scores, out[:, :, 5:30].reshape(-1, 5, 5, 5), out[:, -1, -1]


def objective(result, y, options):
    scores, future, risk = result
    idx = (options == y[:, None]).all(-1).long().argmax(1)
    # Strictly future fields only. Earlier states forecast an entire suffix.
    i, j = torch.triu_indices(5, 5, 1, device=y.device)
    forecast = F.cross_entropy(future[:, i, j].flatten(0, 1), y[:, j].flatten())
    error = (scores.argmax(1) != idx).float()
    return (
        F.cross_entropy(scores, idx)
        + 0.4 * forecast
        + 0.2 * F.binary_cross_entropy_with_logits(risk, error)
    )


def splice(x, y):
    # Recombine operation, constraints and effects as blocks, in original field order.
    order = torch.arange(len(x), device=x.device)
    a, b = (order[torch.randperm(len(x), device=x.device)] for _ in range(2))
    donors = torch.stack([order, a, b, a, b], 1)
    fields = torch.arange(5, device=x.device)
    return x[donors, fields], y[donors, fields]


def retrieve(scores, sim, labels, weights, k=16):
    """Select from a mixed bank using query similarities alone."""
    top, idx = (sim @ weights[:-1]).topk(k, dim=1)
    votes = (top.softmax(1)[..., None] * labels[idx]).sum(1)
    return torch.lerp(scores.softmax(1), votes, weights[-1].sigmoid())
