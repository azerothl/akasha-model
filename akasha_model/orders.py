"""Average conditional log scores over every ordering of five fields."""

import itertools
import math

import torch

from .suffix import Suffix


def predecessor_masks():
    # A particular subset of k predecessors has k! (4-k)! orderings.
    subsets = list(itertools.product((0, 1), repeat=4))
    masks = [[list(s[:j]) + [0] + list(s[j:]) for j in range(5)] for s in subsets]
    weights = [1 / (5 * math.comb(4, sum(s))) for s in subsets]
    return torch.tensor(masks, dtype=torch.float), torch.tensor(weights)


class Orders(Suffix):
    def __init__(self, options):
        super().__init__(options)
        masks, weights = predecessor_masks()
        self.register_buffer("masks", masks)
        self.register_buffer("weights", weights)
        self.register_buffer("hist", torch.zeros(len(options), 16, 5, 24))
        self.register_buffer("support", torch.zeros(len(options)))
        self.register_buffer("calibration", torch.zeros(7))

    def ordered(self, y, position):
        earlier = position[:, None, :] < position[:, :, None]
        codes = self.prefix[torch.arange(5, device=y.device), y]
        return earlier.float() @ codes

    @torch.no_grad()
    def prepare(self, target):
        codes = self.prefix[torch.arange(5, device=target.device), self.options]
        self.hist.copy_(self.masks @ codes[:, None])
        self.support.copy_(torch.bincount(target, minlength=len(self.options)))
        return self.eval()

    def forward(self, p, z, c, prior):
        h = self.context(p, z, c)[:, None, None]
        marginal = self.logits(h, 0.0).log_softmax(-1)
        forecast = self.logits(h, self.hist).log_softmax(-1)
        scores = (forecast - marginal).gather(
            -1, self.options[None, :, None, :, None].expand(len(p), -1, 16, -1, 1)
        )
        return prior + self.scale * (scores.squeeze(-1).sum(-1) * self.weights).sum(-1)

    def signals(self, scores):
        prob = scores.softmax(1)
        top, idx = prob.topk(2)
        count = self.support[idx[:, 0]]
        mass = top[:, 0]
        return torch.stack(
            (
                mass,
                mass - top[:, 1],
                count.log1p(),
                (prob * (self.support == 0)).sum(1),
                (count == 0).float(),
                mass * (count >= 3),
            ),
            1,
        )

    def confidence(self, scores):
        return (self.signals(scores) @ self.calibration[:-1] + self.calibration[-1]).sigmoid()
