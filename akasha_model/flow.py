"""Conditional event-pair trajectories and clause-memory distillation."""

import torch
from torch import nn
from torch.nn import functional as F

from .foresight import resolve
from .jointcast import JointCast


class Transition(nn.Module):
    """Residual prediction of a pair given the prefix forecast and preceding pair."""

    def __init__(self):
        super().__init__()
        self.previous = nn.Linear(384, 64, bias=False)
        self.condition = nn.Linear(384, 64)
        self.out = nn.Linear(64, 384, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, forecast, previous):
        update = self.previous(previous) * self.condition(forecast).sigmoid()
        return F.normalize(forecast + self.out(update), dim=-1)


class Flow(JointCast):
    """Use continuous feedback for decisions and discrete beam search for process paths."""

    def __init__(self, tasks, conditional=True):
        super().__init__(tasks)
        self.transition = Transition() if conditional else None

    def recurrent(self, direct):
        if self.transition is None:
            return direct
        first, second, third = direct.unbind(-2)
        second = self.transition(second, first)
        third = self.transition(third, second)
        return torch.stack((first, second, third), -2)

    def horizons(self, sequence):
        return self.recurrent(super().horizons(sequence))

    def train_forecast(self, sequence, bank, y):
        direct = super().horizons(sequence)
        free = self.recurrent(direct)
        if self.transition is None:
            return free, free.new_zeros(())
        # Only the auxiliary likelihood reads preceding observed pairs.
        valid = (y[:, :-1] >= 0) & (y[:, 1:] >= 0)
        conditional = self.transition(direct[:, 1:], bank[y[:, :-1].clamp_min(0)])
        nll = F.cross_entropy(
            (conditional @ bank.T / 0.08).transpose(1, 2), y[:, 1:].clamp_min(0), reduction="none"
        )
        return free, (nll * valid).sum() / valid.sum().clamp_min(1)

    def decode(self, sequence, bank, width=8):
        if width < 1 or not len(bank):
            raise ValueError("need a positive beam width and a nonempty pair bank")
        base = super().horizons(sequence)
        if self.transition is None:
            return (base @ bank.T).argmax(-1)
        logp = (base[:, 0] @ bank.T / 0.08).log_softmax(-1)
        score, first = logp.topk(min(width, len(bank)))
        path = first.unsqueeze(-1)
        for h in (1, 2):
            pred = self.transition(base[:, h, None], bank[path[:, :, -1]])
            step = (pred @ bank.T / 0.08).log_softmax(-1)
            paths = (score[:, :, None] + step).flatten(1)
            score, idx = paths.topk(min(width, paths.shape[1]))
            prefix = path.gather(1, (idx // len(bank)).unsqueeze(-1).expand(-1, -1, h))
            path = torch.cat((prefix, (idx % len(bank)).unsqueeze(-1)), dim=-1)
        return path[:, 0]


def memory_targets(memory, head, events):
    """Distribution over six confirmed statuses, absence, revocation and conflict."""
    old, link, new = events.unbind(1)
    first, last = memory.associate(old)[0], memory.associate(new)[0]
    relation = memory.relation(link) + head.relation(head.shared(link))
    confirmed, state = resolve(first, last, relation, link.abs().sum(-1) > 0, new.abs().sum(-1) > 0)
    return torch.cat((confirmed, state[:, 1:]), 1), relation


def memory_loss(memory, head, events, target, operator, truth, kind):
    pred, relation = memory_targets(memory, head, events)
    logp = pred.clamp_min(1e-8).log()
    # Hard supervision protects against a teacher that mistakes a contradiction for an update.
    return (
        F.kl_div(logp, target.detach(), reduction="batchmean")
        + 0.5 * F.nll_loss(logp, truth)
        + 0.25
        * F.kl_div(relation.log_softmax(1), operator.detach().softmax(1), reduction="batchmean")
        + 0.25 * F.cross_entropy(relation, kind)
    )
