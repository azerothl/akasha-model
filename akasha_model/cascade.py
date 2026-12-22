"""Order-sensitive adapters for a frozen native NCM student."""

import torch
from torch import nn
from torch.nn import functional as F


class ContextStudent(nn.Module):
    """Preserve the student's sum and learn a local, ordered residual."""

    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.position = nn.Parameter(torch.randn(16, 64) * 0.1)
        self.local = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64))
        self.mix = nn.Linear(128, 96)
        self.query = nn.Linear(64, 48)
        self.delta = nn.Linear(48, 384, bias=False)
        nn.init.zeros_(self.delta.weight)

    def forward(self, ids):
        if ids.size(-1) % 16:
            raise ValueError("expected 16 equal blocks")
        emb = self.base.table(ids)
        blocks = emb.unflatten(-2, (16, -1)).sum(-2)
        total = blocks.sum(-2)
        original = self.base.project(total)
        h = self.local(blocks) + self.position
        before = F.pad(h[..., :-1, :], (0, 0, 1, 0))
        key, value = self.mix(torch.cat((before, h), -1)).chunk(2, -1)
        query = self.query(F.layer_norm(total, (64,)))
        logits = (key * query.unsqueeze(-2)).sum(-1) / (48**0.5)
        active = ids.unflatten(-1, (16, -1)).ne(0).any(-1)
        weights = logits.masked_fill(~active, -1e4).softmax(-1) * active
        update = (value.tanh() * weights.unsqueeze(-1)).sum(-2)
        return F.normalize(original + self.delta(update), dim=-1)


def temporal_loss(mem, events, classes, relation):
    """Match the post-update distribution and detect contradicting simultaneous evidence."""
    first, link, last = events.unbind(1)
    a = mem.associate(first)[0]
    b = mem.associate(last)[0]
    op = mem.relation(link)
    updated, conflict = mem.update(a, b, op)
    x, y = classes.unbind(1)
    one = F.one_hot(x, 6).float()
    two = F.one_hot(y, 6).float()
    targets = torch.stack((two, (one + two) * 0.5, F.one_hot(x ^ 1, 6).float(), one), 1)
    selected = targets.gather(1, relation[:, None, None].expand(-1, 1, 6)).squeeze(1)
    wrong = (relation == 1) & (x != y)
    return (
        -(selected * updated.clamp_min(1e-8).log()).sum(1).mean()
        + F.mse_loss(conflict, wrong.float())
        + 0.5 * F.cross_entropy(op, relation)
    )
