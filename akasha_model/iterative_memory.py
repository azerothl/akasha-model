"""Tied latent messages for retrieved decision fields."""

import torch
from torch import nn
from torch.nn import functional as F

from .composition import independent
from .primitive import PrimitiveMemory


class IterativeMemory(PrimitiveMemory):
    def __init__(self):
        super().__init__()
        self.rounds = 3
        self.encode = nn.Linear(8, 24)
        self.position = nn.Parameter(torch.randn(5, 24) * 0.1)
        self.update = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 24))
        self.read = nn.Linear(24, 4)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        self.register_buffer(
            "invalid", torch.tensor([[False] * 4] + [[False, False, True, True]] * 4)
        )

    def forward(self, sim, labels, options, lexical, excluded=None):
        initial, votes, _ = self.fields(sim, labels, excluded)
        lexical_fields = (lexical @ F.one_hot(options, 4).float().flatten(1)).reshape(-1, 5, 4)
        marg = initial
        state = self.position
        base = initial.clamp_min(0.005).log()
        # Limit the total correction when retrieval already strongly favours one value.
        trust = 1 - initial.amax(-1, keepdim=True)
        for _ in range(self.rounds):
            h = self.encode(torch.cat((marg, lexical_fields), -1)) + state
            context = (h.sum(1, keepdim=True) - h) / 4
            state = (h + self.update(torch.cat((h, context), -1))).tanh()
            marg = (
                (base + trust * self.read(state).tanh()).masked_fill(self.invalid, -1e4).softmax(-1)
            )
        features = torch.cat((marg.topk(2).values.flatten(1), initial.amax(2)), 1)
        ratio = self.mix(features).sigmoid()
        return torch.lerp(lexical, independent(marg, options), ratio), marg, votes
