"""Direct prediction of three future contexts with optional temporal supervision."""

import torch
from torch import nn
from torch.nn import functional as F

from .branch import NativeNCM


class JointCast(nn.Module):
    """Reuse the first-pair predictor and share its trunk across three horizons."""

    def __init__(self, tasks, direct=True):
        super().__init__()
        self.net = NativeNCM("compact", tasks)
        self.tail = nn.Linear(128, 768) if direct else None

    def horizons(self, sequence):
        if self.tail is None:
            return self.net.first(sequence).unsqueeze(-2)
        layers = self.net.first.project
        shared = layers[2](layers[1](layers[0](sequence.flatten(-2))))
        vectors = torch.cat((layers[3](shared), self.tail(shared)), -1)
        return F.normalize(vectors.unflatten(-1, (3, 384)), dim=-1)

    def forward(self, sequence):
        pred = self.horizons(sequence)
        if self.tail is None:
            return pred[..., 0, :]
        first, second, third = pred.unbind(-2)
        return F.normalize(first + 0.5 * second + 0.25 * third, dim=-1)

    def decide(self, task, ids, options, bias):
        x = self.net.encoder(ids)
        return self.net.head(task, x, self(x), bias, options, False)[0]


def forecast_loss(pred, bank, targets):
    """Ignore missing and out-of-bank labels, including entirely censored tails."""
    n = pred.shape[1]
    y = targets[:, :n]
    logits = pred @ bank.T / 0.08
    valid = y >= 0
    loss = F.cross_entropy(logits.transpose(1, 2), y.clamp_min(0), reduction="none")
    per_step = (loss * valid).sum(0) / valid.sum(0).clamp_min(1)
    if n == 1:
        return per_step[0]
    return per_step[0] + 0.5 * per_step[1] + 0.25 * per_step[2]


def temporal_loss(pred, teacher, valid):
    """Match both states and changes. Never link across a censored horizon."""
    target = teacher.detach()

    def distance(x, y, mask):
        d = (x - y).square().sum(-1)
        return (d * mask).sum() / mask.sum().clamp_min(1)

    return distance(pred, target, valid) + 0.5 * distance(
        pred.diff(dim=1), target.diff(dim=1), valid[:, 1:] & valid[:, :-1]
    )


def supported_path(logits, paths):
    """Maximize summed log probability over whole training trajectories."""
    if logits.ndim != 3 or logits.shape[1] != 3:
        raise ValueError("expected three horizon logits")
    if paths.ndim != 2 or paths.shape[1] != 3 or not len(paths):
        raise ValueError("need a nonempty bank of three-pair paths")
    if ((paths < 0) | (paths >= logits.shape[-1])).any():
        raise ValueError("path contains an unknown pair")
    scores = sum(logits[:, h, paths[:, h]] for h in range(3))
    return paths[scores.argmax(1)]
