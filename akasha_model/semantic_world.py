"""Shared state for joint dossier scoring and simulated business dynamics."""

import torch
from torch import nn
from torch.nn import functional as F

from .case_world import PLANS, CaseWorld


class SharedWorld(nn.Module):
    def __init__(self, tasks):
        super().__init__()
        self.case = CaseWorld()
        self.semantic = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 64), nn.GELU(), nn.Linear(64, 32)
        )
        self.native = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 32))
        self.flags = nn.Linear(10, 3)
        self.heads = nn.ModuleDict({t: nn.Linear(10, 25) for t in tasks})
        for head in self.heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def state(self, clauses, context):
        words = self.semantic(clauses).mean(1)
        return self.case.encode(torch.cat((words, context), 1))

    def predict(self, h, actions):
        code = F.normalize(self.case.command(actions), dim=-1)
        states = self.case.world.forecast(h, F.pad(code, (0, 0, 0, 6)))[:, :2]
        return self.case.read(states)

    def score(self, task, z, c, prior, options):
        h = self.case.encode(torch.cat((self.native(z.mean(1)), c), 1))
        correction = self.heads[task](h).reshape(-1, 5, 5)
        return prior + correction[:, torch.arange(5, device=c.device), options].sum(-1)


def paired_loss(a, b, states):
    logits = F.normalize(a, dim=1) @ F.normalize(b, dim=1).T / 0.12
    same = (states[:, None] == states).all(-1).float()
    weights = same / same.sum(1, keepdim=True)
    return F.cross_entropy(logits, weights)


def permitted(flags, plans):
    """Host simulation. Only authoritative states may authorize a commit."""
    verified, permission, blocked = flags.unbind(1)
    valid = torch.ones((len(flags), len(plans)), dtype=torch.bool, device=flags.device)
    active = valid.clone()
    known = (flags >= 0).all(1)[:, None]
    verified = verified[:, None] == 1
    permission = permission[:, None] == 1
    blocked = blocked[:, None] != 0
    for action in plans.T:
        committing = active & (action == 2)
        valid = valid & (~committing | (known & verified & permission & ~blocked))
        verified = verified | (active & (action == 0))
        permission = torch.where(active & (action == 1), ~blocked, permission)
        active = active & (action != 2) & (action != 3)
    return valid


def replan(scores, flags):
    plans = torch.tensor(PLANS, device=scores.device)
    return scores.masked_fill(~permitted(flags, plans), -torch.inf).argmax(1)
