"""Learn the next pair of completed activities in the space of future contexts."""

import torch
from torch import nn
from torch.nn import functional as F


class NextContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(3 * 384), nn.Linear(3 * 384, 128), nn.GELU(), nn.Linear(128, 384)
        )

    def forward(self, sequence):
        return F.normalize(self.project(sequence.flatten(-2)), dim=-1)


def paired_meanings(vectors, classes):
    """Align variants while separating antonyms, without treating duplicates as negatives."""
    if len(classes) != len(vectors):
        raise ValueError("one label per phrase required")
    sim = vectors @ vectors.T / 0.08
    same = classes[:, None] == classes[None, :]
    diagonal = torch.eye(len(classes), device=classes.device, dtype=torch.bool)
    pos = same & ~diagonal
    logits = sim.masked_fill(diagonal, -1e4)
    logp = logits.log_softmax(1)
    n = pos.sum(1)
    return -((logp * pos).sum(1) / n.clamp_min(1)).sum() / (n > 0).sum().clamp_min(1)
