"""Estimate the incremental utility of lookahead using pre-simulation evidence."""

import torch
from torch import nn

from .compact_world import SplitWorld
from .semantic_world import permitted

BUDGETS = (0, 2, 4, 16)


def gains(rewards, choices):
    value = rewards.gather(1, choices)
    return value[:, 1:] - value[:, :1]


class UtilityWorld(SplitWorld):
    def __init__(self, tasks):
        super().__init__(tasks)
        self.value = nn.Sequential(nn.Linear(30, 48), nn.GELU(), nn.Linear(48, 3))
        self.register_buffer("sizes", torch.tensor(BUDGETS))
        self.register_buffer("cost", torch.tensor([0.01, 0.02, 0.08]))

    def estimate(self, h, rank):
        x = torch.cat(
            (
                h,
                rank.softmax(1),
                self.flags(h).sigmoid(),
                rank.isfinite().float().mean(1, keepdim=True),
            ),
            1,
        )
        return self.value(x)

    def route(self, h, flags, plans):
        rank = self.propose(h).masked_fill(~permitted(flags, plans), -torch.inf)
        net = self.estimate(h, rank) - self.cost
        choices = torch.cat((torch.zeros_like(net[:, :1]), net), 1)
        return rank, self.sizes[choices.argmax(1)]
