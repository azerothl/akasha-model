"""Frozen phrase memory, learned corrections and selective lookahead."""

import torch
from torch import nn
from torch.nn import functional as F

from .case_world import returns
from .semantic_world import permitted
from .utility_world import UtilityWorld


class RegretWorld(UtilityWorld):
    def __init__(self, tasks):
        super().__init__(tasks)
        self.register_buffer("keys", torch.zeros(48, 64, dtype=torch.long))
        self.register_buffer("stable", torch.zeros(48, 384))
        self.register_buffer("anchors", torch.zeros(6, 384))
        self.register_buffer("positions", torch.arange(64).float())
        self.uncertain = nn.Linear(384, 1)
        self.effect = nn.Sequential(nn.Linear(22, 32), nn.GELU(), nn.Linear(32, 1))
        self.regret = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 10))

    def plastic(self, x):
        # Weight later trigrams more heavily to distinguish reversed corrections.
        t = self.positions / (x.ne(0).sum(-1, keepdim=True).clamp_min(1))
        pooled = (self.encoder.table(x) * (0.35 + t.square())[..., None]).sum(-2)
        return F.normalize(self.encoder.project(pooled), dim=-1)

    def recall(self, x):
        matches = (x[..., None, :] == self.keys).all(-1)
        found = matches.any(-1)
        frozen = self.stable[matches.long().argmax(-1)]
        return frozen, found

    def conflict_logits(self, x, codes):
        return self.uncertain(codes).squeeze(-1)

    def read_memory(self, x, c, mode="contrast"):
        frozen, known = self.recall(x)
        if mode == "stable":
            novel = self.encoder(x)
            conflict = torch.zeros_like(known, dtype=c.dtype)
        else:
            codes = self.plastic(x)
            weights = (codes @ self.anchors.T / 0.04).softmax(-1)
            novel = weights @ self.stable[:6]
            conflict = self.conflict_logits(x, codes).sigmoid()
        clauses = torch.where(known[..., None], frozen, novel)
        h = self.case.encode(torch.cat((self.semantic(clauses).mean(1), c), 1))
        return h + self.dynamics(h), conflict.masked_fill(known, 0).amax(1), known.all(1)

    def outcomes(self, h, ids, plans):
        k = ids.size(1)
        repeated = h.repeat_interleave(k, 0)
        pred = self.predict(repeated, plans[ids.flatten()]).sigmoid().reshape(len(h), k, 2, 6)
        features = torch.cat((repeated, pred.reshape(-1, 12)), 1)
        return returns(pred) + self.effect(features).reshape_as(ids)

    def simulate(self, h, rank, plans, k):
        ids = rank.topk(k).indices
        value = self.outcomes(h, ids, plans)
        value = value.masked_fill(~rank.gather(1, ids).isfinite(), -torch.inf)
        return ids.gather(1, value.argmax(1, keepdim=True)).flatten()

    def risks(self, h, rank, conflict, known):
        x = torch.cat(
            (
                h,
                rank.softmax(1),
                self.flags(h).sigmoid(),
                rank.isfinite().float().mean(1, keepdim=True),
                conflict[:, None],
                known[:, None].float(),
            ),
            1,
        )
        return self.regret(x).split((3, 3, 4), 1)

    def select(self, h, flags, plans, conflict, known):
        rank = self.propose(h).masked_fill(~permitted(flags, plans), -torch.inf)
        gain, loss, error = self.risks(h, rank, conflict, known)
        advantage = gain - 1.5 * loss.relu() - self.cost
        choice = torch.cat((torch.zeros_like(gain[:, :1]), advantage), 1).argmax(1)
        choice = choice.masked_fill(known, 0)
        prob = error.gather(1, choice[:, None]).flatten().sigmoid()
        risk = torch.maximum(prob, conflict)
        risk = risk.masked_fill((flags < 0).any(1), 1.0)
        return rank, self.sizes[choice], risk


class SeparateConflict(RegretWorld):
    """Estimate evidence for simultaneous contradictory status claims separately."""

    def __init__(self, tasks):
        super().__init__(tasks)
        self.cues = nn.Embedding(4096, 1, padding_idx=0)
        nn.init.zeros_(self.cues.weight)
        self.bias = nn.Parameter(torch.tensor(-3.0))

    def conflict_logits(self, x, codes):
        return self.cues(x).sum(-2).squeeze(-1) + self.bias
