"""Context-dependent compatibility over a complete five-field decision."""

import torch
from torch import nn
from torch.nn import functional as F


class TupleEnergy(nn.Module):
    def __init__(self, options):
        super().__init__()
        self.register_buffer("options", options.clone())
        self.register_buffer("count", torch.zeros(len(options)))
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("calibration", torch.zeros(7))
        self.code = nn.Sequential(nn.Linear(25, 32), nn.GELU(), nn.Linear(32, 16))
        self.query = nn.Sequential(
            nn.LayerNorm(131), nn.Linear(131, 32), nn.GELU(), nn.Linear(32, 16)
        )
        self.register_buffer("design", F.one_hot(options, 5).float().flatten(1))
        self.register_buffer("table", torch.zeros(len(options), 16))

    def forward(self, p, z, h, prior):
        q = self.query(torch.cat([p.flatten(1), z.mean(1), h], 1))
        keys = self.code(self.design) if self.training else self.table
        return prior + self.scale * (q @ keys.T)

    @torch.no_grad()
    def freeze(self, target):
        self.table.copy_(self.code(self.design))
        self.count.copy_(torch.bincount(target, minlength=len(self.options)))
        return self.eval()

    def diagnostics(self, p, scores, prior):
        prob = scores.softmax(1)
        top, idx = prob.topk(2)
        winner = idx[:, 0]
        # Distinguish diffuse decisions, absent support and conflicting fields.
        seen = self.count[winner]
        conflict = (self.options[winner] != p.argmax(-1)).float().mean(1)
        signals = torch.stack(
            (
                top[:, 0],
                top[:, 0] - top[:, 1],
                seen.log1p(),
                (prob * (self.count == 0)).sum(1),
                conflict,
                (prior.argmax(1) != winner).float(),
            ),
            1,
        )
        return signals

    def confidence(self, signals):
        return (signals @ self.calibration[:-1] + self.calibration[-1]).sigmoid()
