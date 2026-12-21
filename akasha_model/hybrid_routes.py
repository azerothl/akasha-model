"""Train-only catalogue vocabulary and soft paths for dynamic tools."""

import torch
from torch import nn


class Routes(nn.Module):
    def __init__(self, width, paths):
        super().__init__()
        self.paths = paths
        self.vocab = [sorted({p[i] for ps in paths.values() for p in ps}) for i in range(2)]
        if not all(self.vocab):
            raise ValueError("empty route vocabulary")
        self.intent = nn.Linear(width, len(self.vocab[0]))
        self.family = nn.Linear(width + len(self.vocab[0]), len(self.vocab[1]))

    def membership(self, names, width):
        # A row with no known tools stays neutral and must still pass host checks.
        if len(set(names)) != len(names) or len(names) > width:
            raise ValueError("invalid catalog")
        m = torch.zeros(width, *map(len, self.vocab))
        for i, name in enumerate(names):
            for intent, family in self.paths.get(name, ()):
                m[i, self.vocab[0].index(intent), self.vocab[1].index(family)] = 1
        return m

    def forward(self, x, b):
        valid = b["marker_mask"].unsqueeze(-1)
        pool = (x * valid).sum(1) / valid.sum(1)
        intent = self.intent(pool).softmax(-1)
        family = self.family(torch.cat([pool, intent], -1)).softmax(-1)
        pairs = intent[:, :, None] * family[:, None, :]
        paths = b["paths"]
        mass = (paths * pairs[:, None]).sum((-1, -2))
        # Unit residual guarantees support for unseen tools and minority paths.
        return torch.log1p(mass), (intent, family)


def route_targets(b):
    mass = (b["paths"] * b["target"][:, :, None, None]).sum(1)
    return [t / t.sum(1, keepdim=True).clamp_min(1e-8) for t in (mass.sum(2), mass.sum(1))]


def route_loss(b, levels):
    losses = []
    for target, prob in zip(route_targets(b), levels, strict=True):
        losses.append(-(target * prob.clamp_min(1e-9).log()).sum() / target.sum().clamp_min(1))
    return sum(losses)
