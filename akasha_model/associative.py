"""Associative clause memory and a learned update rule over two observations."""

import torch
from torch import nn

from .regret import RegretWorld


class EventMemory(RegretWorld):
    def __init__(self, tasks, bank_size):
        super().__init__(tasks)
        self.register_buffer("bank", torch.zeros(bank_size, 384))
        self.register_buffer("calibration", torch.zeros(10))
        self.status = nn.Linear(384, 6)
        self.relation = nn.Linear(384, 4)
        self.register_buffer("opposite", torch.tensor([1, 0, 3, 2, 5, 4]))

    def associate(self, vec):
        similarity = vec @ self.bank.T
        best = similarity.unflatten(-1, (-1, 6)).amax(-2)
        return self.status(vec) + 10 * best, best.amax(-1)

    def update(self, first, last, operator):
        # Ordered correction, simultaneous evidence, withdrawal, retrospective.
        a, b = first.softmax(-1), last.softmax(-1)
        w = operator.softmax(-1)
        joint = torch.stack((b, (a + b) * 0.5, a.index_select(-1, self.opposite), a), -2)
        confidence = (a * b).sum(-1)
        return (joint * w[..., None]).sum(-2), w[..., 1] * (1 - confidence)

    def remember(self, x, events, c, temporal=True, *, resolver=None):
        previous, link, current = events.unbind(-2)
        frozen, known = self.recall(x)
        changed = link.abs().sum(-1) > 0
        first, _ = self.associate(previous)
        last, similarity = self.associate(current)
        if resolver is not None:
            present = current.abs().sum(-1) > 0
            probs, state = resolver(self, first, last, link, present)
            conflict = state[..., 1:].sum(-1).amax(1)
            # Never restore the old fact from a static lookup after a change.
            known = known & ~changed & present
            changed = changed | ~present
        else:
            probs, conflict = self.update(first, last, self.relation(link))
            if not temporal:
                probs = first.softmax(-1)
                conflict = torch.zeros_like(conflict)
            probs = torch.where(changed[..., None], probs, last.softmax(-1))
            conflict = conflict.masked_fill(~changed, 0).amax(1)
        codes = self.plastic(x)
        native = (codes @ self.anchors.T / 0.04).softmax(-1)
        top = probs.topk(2).values
        margin = top[..., 0] - top[..., 1]
        agreement = (native.argmax(-1) == probs.argmax(-1)).float()
        # Ambiguous retrieval backs off to the native classifier for static clauses.
        weight = torch.where(changed, 1.0, (margin * 2).clamp(0, 1))
        fused = torch.lerp(native, probs, weight[..., None])
        words = torch.where(known[..., None], frozen, fused @ self.stable[:6])
        h = self.case.encode(torch.cat((self.semantic(words).mean(1), c), 1))
        evidence = torch.stack(
            (
                known.float().mean(1),
                similarity.amin(1),
                margin.amin(1),
                agreement.mean(1),
                changed.any(1).float(),
                conflict,
            ),
            1,
        )
        return h + self.dynamics(h), conflict, known.all(1), evidence

    def diagnostic(self, raw, signals):
        exact, sim, margin, agree, event, conflict = signals.unbind(1)
        return torch.stack(
            (raw, exact, sim, margin, agree, event, conflict, raw * exact, margin * event), 1
        )

    def calibrate(self, raw, signals, flags):
        p = (self.diagnostic(raw, signals) @ self.calibration[:-1] + self.calibration[-1]).sigmoid()
        return torch.maximum(p, signals[:, -1]).masked_fill((flags < 0).any(1), 1.0)

    def guarded(self, risk, events):
        # A fluent final state cannot resolve an ambiguous relation.
        link = events[:, :, 1]
        confidence = self.relation(link).softmax(-1).amax(-1)
        ambiguity = (1 - confidence).masked_fill(link.abs().sum(-1) == 0, 0).amax(1)
        return torch.maximum(ambiguity, risk)
