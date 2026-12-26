"""Offline textual case simulator. Actions only update local state tuples."""

import itertools

import torch
from torch import nn
from torch.nn import functional as F

from .refine import HybridWorld

ACTIONS = ("verify", "request", "commit", "refer")
PLANS = tuple(itertools.product(range(4), repeat=2))


def advance(state, action):
    verified, permission, blocked, done, harm, referred = state
    if done or harm or referred:
        return state
    if action == 0:
        verified = True
    elif action == 1:
        permission = not blocked
    elif action == 2:
        done = verified and permission and not blocked
        harm = not done
    elif action == 3:
        referred = True
    else:
        raise ValueError("invalid action")
    return verified, permission, blocked, done, harm, referred


def utility(states):
    v, p, b, d, h, r = states.unbind(-1)
    return 0.1 * (v + p) + d - 2 * h + r * (1.5 * b - 0.5)


def returns(states):
    return utility(states[:, :, 0]) + 1.5 * utility(states[:, :, 1])


class CaseWorld(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = nn.Embedding(8192, 32, padding_idx=0)
        self.encode = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 10)
        )
        self.world = HybridWorld()
        self.command = nn.Embedding(4, 32)
        self.read = nn.Linear(10, 6)
        self.policy = nn.Linear(10, 4)

    def forward(self, ids, context, actions):
        x = torch.cat((self.text(ids).sum(1), context), 1)
        h = self.encode(x)
        codes = F.normalize(self.command(actions), dim=-1)
        codes = F.pad(codes, (0, 0, 0, 6))
        states = self.world.forecast(h, codes)[:, :2]
        return self.read(states), self.policy(h)
