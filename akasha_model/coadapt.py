"""Joint native forecasting and option scoring with workflow-specific representations."""

import torch
from torch import nn
from torch.nn import functional as F

from .branch import Specialist
from .cascade import ContextStudent
from .flow import Flow
from .history_fusion import NativeStudent


class WorkflowAdapter(nn.Module):
    """Read three segment roles and learn a separate residual for each one."""

    def __init__(self):
        super().__init__()
        self.down = nn.Linear(384, 32)
        self.mix = nn.Sequential(nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 96))
        self.up = nn.Linear(32, 384, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        roles = self.down(x)
        update = self.mix(roles.flatten(1)).reshape_as(roles)
        return F.normalize(x + self.up(update), dim=-1)


class CoAdapt(Flow):
    """Reuse the compact trajectory decoder on either of the two native stacks."""

    def __init__(self, tasks, large, specialize):
        super().__init__(tasks)
        self.large = large
        if large:
            self.net.encoder = ContextStudent(NativeStudent()).requires_grad_(True)
            self.specialist = Specialist(tasks)
        self.adapters = (
            nn.ModuleList(WorkflowAdapter() for _ in range(tasks)) if specialize else None
        )

    def decide(self, task, ids, options, bias, reader=None):
        t, prior = task, bias
        x = self.net.encoder(ids)
        if self.adapters is not None:
            x = self.adapters[t](x)
        future = self(x)
        if self.large:
            if reader is None:
                raise ValueError("the large model needs the frozen workflow reader")
            prior = reader(torch.cat((x.mean(1), x[:, 2] - x[:, 0]), 1), prior)
        logits, _ = self.net.head(t, x, future, prior, options, False)
        if self.large:
            logits = self.specialist(t, x, future, logits, options)[0]
        return logits


def field_loss(scores, options, y):
    correct = options[None] == options[y, None]
    mass = (scores.softmax(1).unsqueeze(-1) * correct).sum(1)
    return -mass.clamp_min(1e-8).log().mean()
