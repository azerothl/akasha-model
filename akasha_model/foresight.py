"""Autonomous next-context rollouts from a frozen one-step predictor."""

import torch
from torch import nn
from torch.nn import functional as F


class Rollout(nn.Module):
    """Update a shared latent state from predicted contexts only."""

    def __init__(self, first):
        super().__init__()
        self.first = first.requires_grad_(False)
        self.init = nn.Sequential(nn.LayerNorm(1152), nn.Linear(1152, 96), nn.Tanh())
        self.step = nn.GRUCell(384, 96)
        self.output = nn.Linear(96, 384)

    def forward(self, sequence):
        pred = self.first(sequence)
        state = self.init(sequence.flatten(1))
        outputs = [pred]
        for _ in range(2):
            state = self.step(pred, state)
            pred = F.normalize(self.output(state), dim=-1)
            outputs.append(pred)
        return torch.stack(outputs, 1)

    def pooled(self, sequence):
        # Keep the feature count fixed for paired transfer experiments.
        f = self(sequence)
        return F.normalize(f[:, 0] + 0.5 * f[:, 1] + 0.25 * f[:, 2], dim=-1)


def rollout_loss(pred, targets, bank):
    # The first context is frozen. Skip unobserved later targets.
    logits = pred[:, 1:] @ bank.T / 0.08
    y = targets[:, 1:]
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-1, reduction="sum") / (
        y >= 0
    ).sum().clamp_min(1)


class Decision(nn.Module):
    """Residual field logits and optional joint success estimate."""

    def __init__(self, tasks):
        super().__init__()
        self.shared = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 48), nn.GELU())
        self.relation = nn.Linear(48, 4)
        self.read = nn.Sequential(nn.Linear(4 * 48, 64), nn.GELU(), nn.Dropout(0.15))
        self.output = nn.ModuleList(nn.Linear(64, 25) for _ in range(tasks))
        self.accept = nn.Sequential(nn.Linear(67, 24), nn.GELU(), nn.Linear(24, 1))
        for layer in self.output:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, task, segments, future, prior, options, selective):
        z = self.shared(torch.cat((segments, future[:, None]), 1))
        h = self.read(z.flatten(1))
        delta = self.output[task](h).reshape(-1, 5, 5)
        fields = torch.arange(5, device=options.device)
        scores = prior + delta[:, fields, options].sum(-1)
        if not selective:
            return scores, None
        p = scores.softmax(1)
        top = p.topk(2).values
        side = torch.stack(
            (top[:, 0], top[:, 0] - top[:, 1], (p * p.clamp_min(1e-8).log()).sum(1)), 1
        )
        return scores, self.accept(torch.cat((h, side), 1)).flatten()

    def resolve(self, memory, first, last, link, present):
        operator = memory.relation(link) + self.relation(self.shared(link))
        return resolve(first, last, operator, link.abs().sum(-1) > 0, present)


def resolve(first, last, relation, changed, present):
    """Return a status subdistribution and [confirmed, absent, revoked, conflicting]."""
    a, b = first.softmax(-1), last.softmax(-1)
    update, together, revoke, earlier = relation.softmax(-1).unbind(-1)
    agree = a * b
    confirmed = update[..., None] * b + earlier[..., None] * a + together[..., None] * agree
    confirmed = torch.where(changed[..., None], confirmed, b) * present[..., None]
    conflict = together * (1 - agree.sum(-1)).clamp_min(0)
    state = torch.stack(
        (
            confirmed.sum(-1),
            (~present).float(),
            revoke * changed * present,
            conflict * changed * present,
        ),
        -1,
    )
    return confirmed, state


def state_loss(head, memory, old, new, link, agree, kind):
    """Train with consistent and contradictory simultaneous events plus withdrawals."""
    first = memory.associate(old)[0]
    last = memory.associate(new)[0]
    operator = memory.relation(link) + head.relation(head.shared(link))
    seen = torch.ones_like(agree)
    _, state = resolve(first, last, operator, seen, seen)
    expected = 2 * (kind == 2).long() + 3 * ((kind == 1) & ~agree).long()
    return F.cross_entropy(operator, kind) + F.nll_loss(state.clamp_min(1e-7).log(), expected)


def preserve(scores, anchor, teacher, y):
    """Do not distill a teacher regression. Penalize losing an already correct margin."""
    keep = anchor.argmax(1) == y
    correction = (~keep) & (teacher.argmax(1) == y)
    target = torch.where(correction[:, None], teacher, anchor)
    kl = F.kl_div(scores.log_softmax(1), target.softmax(1), reduction="none").sum(1)
    protect = kl * (1 + keep.float() + correction.float())

    def gap(z):
        good = z.gather(1, y[:, None]).flatten()
        wrong = z.scatter(1, y[:, None], -torch.inf).amax(1)
        return good - wrong

    lost = F.relu(gap(anchor).clamp(0, 0.5) - gap(scores)) * keep
    return protect.mean() + lost.mean()


def selective_cost(scores, success, y, refusal=0.05):
    """Unit error cost and fixed refusal cost with a proper auxiliary success loss."""
    prob = scores.softmax(1).gather(1, y[:, None]).flatten()
    correct = (scores.argmax(1) == y).float()
    # Link the two losses by charging expected error on accepted decisions.
    accept = success.sigmoid()
    cost = accept * (1 - prob) + (1 - accept) * refusal
    return F.binary_cross_entropy_with_logits(success, correct) + cost.mean()
