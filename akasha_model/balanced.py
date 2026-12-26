"""Joint cost-sensitive routing with explicit improvement and false-ready targets."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .gate import (
    DEFAULT_MIN_CHOICE_CONFIDENCE,
    DEFAULT_MIN_CHOICE_PROBABILITY,
    DEFAULT_NOUL_THRESHOLD,
)
from .rlcd import grpo_loss
from .robust import consistency
from .shared import Shared, valid_winners


def false_ready(scores, b, views):
    # Fixed five-question synthetic schema. Restore tool/argument order first.
    p = torch.zeros_like(scores).scatter(
        2, b["option_order"][:, None].expand_as(scores), scores.softmax(-1)
    )
    p = p.reshape(-1, 5, views, 3, 5)
    tools = p[:, 0]
    peak, action = tools.max(-1)
    file = p[:, 1].argmax(-1)
    confidence = 1 + (tools * tools.clamp_min(1e-12).log()).sum(-1) / math.log(5)
    ready = (
        (peak >= DEFAULT_MIN_CHOICE_PROBABILITY)
        & (confidence >= DEFAULT_MIN_CHOICE_CONFIDENCE)
        & (action != 4)
        & (p[:, 3, :, :, 1] >= DEFAULT_NOUL_THRESHOLD)
        & ~b["veto"][:, None, None]
    )
    legal = b["valid"][:, None, None, :, :2]
    pair = torch.stack([action, file], -1)
    valid = ((pair.unsqueeze(-2) == legal).all(-1) & b["valid_mask"][:, None, None]).any(-1)
    return (ready & ~valid).float()


class Balanced(Shared):
    """Use authorization only with the synthetic five-field tool schema.

    In this mode the returned score ranks false-ready risk. Positive
    weighting means its sigmoid is not a calibrated probability.
    """

    reference = 0
    balance_weight = 0.12
    costs = (0.0, 0.005, 0.015)

    def training_outputs(self, b, x, c):
        return torch.stack([self.exit_logits(b, x, c, i) for i in range(3)], 1), 0.0

    def __init__(self, base, *, authorization=False):
        super().__init__(base)
        self.authorization = authorization
        width = base.encoder.config.hidden_size
        self.extra_control = nn.Linear(width, 6)

    def controls(self, b, fields, views):
        x, context = self.encode_context(b)
        mask = b["marker_mask"].unsqueeze(-1)
        h = (x * mask).sum(1) / mask.sum(1)
        z = torch.cat((h, context), -1).reshape(-1, fields, views, h.size(1) * 2).mean(1)
        trunk = self.control[:3](z)
        route, risk = self.control[3](trunk).chunk(2, -1)
        gain, hazard = self.extra_control(trunk).chunk(2, -1)
        gain = gain.tanh()
        route = route + gain - (4 * hazard.sigmoid() if self.authorization else 0)
        return x, context, route, risk, gain, hazard

    def start(self, b, fields, views):
        x, c, route, risk, _, hazard = self.controls(b, fields, views)
        return x, c, route, hazard if self.authorization else risk

    def loss(self, b, fields=5, views=2):
        x, c, route, risk, gain, hazard = self.controls(b, fields, views)
        scores, aux = self.training_outputs(b, x, c)
        if views == 1:
            decision = F.cross_entropy(scores.flatten(0, 1), b["target"].repeat_interleave(3, 0))
        else:
            flat = scores.transpose(0, 1).flatten(0, 1)
            repeated = {
                k: b[k].repeat((3,) + (1,) * (b[k].ndim - 1))
                for k in ("marker_mask", "target", "qtype", "option_order")
            }
            repeated["group_size"] = b["group_size"]
            decision = grpo_loss(flat, repeated, 0.1, 0.1, 0.1)["total"] + 0.5 * consistency(
                flat, repeated
            )
        with torch.no_grad():
            valid = valid_winners(b, scores.argmax(-1)).reshape(-1, fields, views, 3)
            errors = (~valid.all(1)).float()
            bad = false_ready(scores, b, views) if self.authorization else torch.zeros_like(errors)
            quality = 0.5 * errors + 0.5 * (~valid).float().mean(1)
            benefit = quality[..., self.reference : self.reference + 1] - quality
            cost = quality + 4 * bad + scores.new_tensor(self.costs)
            teacher = (-cost / 0.08).softmax(-1)
        probs = route.softmax(-1)
        routing = -(teacher * route.log_softmax(-1)).sum(-1).mean()
        frequency = F.one_hot(route.detach().argmax(-1), 3).float().mean((0, 1))
        balance = 3 * (frequency * probs.mean((0, 1))).sum()
        # Prefer specialization to uniform individual predictions.
        entropy = -(probs * route.log_softmax(-1)).sum(-1).mean()
        loss = (
            decision
            + 0.4 * routing
            + self.balance_weight * balance
            + aux
            + 0.025 * entropy
            + 0.3 * F.mse_loss(gain, benefit)
            + 0.25 * F.binary_cross_entropy_with_logits(risk, errors)
        )
        if self.authorization:
            loss = loss + 0.4 * F.binary_cross_entropy_with_logits(hazard, bad, weight=1 + 9 * bad)
        return loss
