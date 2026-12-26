"""Proper reward with optional auxiliary supervision for linked decisions."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .hybrid_routes import route_loss
from .rlcd import grpo_loss


@dataclass(frozen=True)
class Weights:
    rlcd: bool = True
    levels: float = 1.0
    coherence: float = 0.1


def tuple_loss(logits, b):
    """Negative log mass of the union of explicitly valid complete answers.

    Empty constraint sets (contradictory annotations) provide no joint supervision.
    Single-field supervision is handled separately, even on these rows.
    """
    if not b["valid_mask"].any():
        return logits.sum() * 0
    valid = b["valid"]
    n, alternatives, fields = valid.shape
    logp = logits.log_softmax(-1)
    ordered = torch.zeros_like(logp).scatter(1, b["option_order"], logp)
    grouped = ordered.reshape(n, fields, -1, logits.size(1)).transpose(1, 2)
    scores = grouped.gather(
        -1, valid.transpose(1, 2)[:, None].expand(-1, grouped.size(1), -1, -1)
    ).sum(2)
    selected = b["valid_mask"].any(1)
    scores = scores[selected].masked_fill(~b["valid_mask"][selected, None, :], -torch.inf)
    return -scores.logsumexp(-1).mean()


def objective(model, b, logits, aux, weights):
    if weights.rlcd:
        loss = grpo_loss(logits, b, 0.1, 0.1, 0.1)["total"]
    else:
        loss = F.cross_entropy(logits, b["target"])
    if weights.levels and "levels" in aux:
        loss = loss + weights.levels * 0.2 * route_loss(b, aux["levels"])
    if weights.levels and "codes" in aux:
        loss = loss + weights.levels * 0.1 * model.generator.supervision(aux["codes"], b)
    if weights.coherence:
        loss = loss + weights.coherence * tuple_loss(logits, b)
    return loss
