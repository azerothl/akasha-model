"""Differentiable feedback of predicted event pairs and selective decision updates."""

import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Feedback(nn.Module):
    """Slide the observation window using a mixture of native context codes."""

    def __init__(self, first):
        super().__init__()
        self.first = first.requires_grad_(False)
        self.adapter = nn.Sequential(
            nn.LayerNorm(1152), nn.Linear(1152, 96), nn.GELU(), nn.Linear(96, 384)
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, sequence, bank, codes, k=3, *, lock_first=False):
        if not 1 <= k <= len(bank) or bank.shape != codes.shape:
            raise ValueError("invalid feedback dictionary or width")
        predictions = []
        for horizon in range(3):
            base = self.first(sequence)
            pred = (
                base
                if lock_first and horizon == 0
                else F.normalize(base + self.adapter(sequence.flatten(1)), dim=-1)
            )
            predictions.append(pred)
            if horizon < 2:
                values, indices = (pred @ bank.T).topk(k)
                weights = (values / 0.08).softmax(-1)
                feedback = (weights[..., None] * codes[indices]).sum(1)
                sequence = torch.cat((sequence[:, 1:], feedback[:, None]), 1)
        return torch.stack(predictions, 1)

    def pooled(self, sequence, bank, codes, k=3, *, lock_first=False):
        f = self(sequence, bank, codes, k, lock_first=lock_first)
        return F.normalize(f[:, 0] + 0.5 * f[:, 1] + 0.25 * f[:, 2], dim=-1)


def feedback_loss(pred, y, bank):
    """Supervise all observed pairs. Missing targets contribute zero."""
    logits = (pred @ bank.T) / 0.08
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-1, reduction="sum") / (
        y >= 0
    ).sum().clamp_min(1)


def tiers(anchor, teacher, y, margin):
    """Separate low-consensus labels before looking for useful corrections."""
    clear = margin >= 0.05
    keep = anchor.argmax(-1) == y
    correct = teacher.argmax(-1) == y
    return clear & keep, clear & ~keep & correct, ~clear


def selective_distill(scores, anchor, teacher, y, margin):
    easy, hard, ambiguous = tiers(anchor, teacher, y, margin)
    reference = torch.where(hard[:, None], teacher, anchor)
    kl = F.kl_div(scores.log_softmax(1), reference.softmax(1), reduction="none").sum(1)
    ce = F.cross_entropy(scores, y, reduction="none")

    def gap(z):
        good = z.gather(1, y[:, None]).flatten()
        return good - z.scatter(1, y[:, None], -torch.inf).amax(1)

    safe = gap(anchor).clamp(0, 0.5)
    penalty = F.relu(safe - gap(scores)) * easy + F.relu(0.25 - gap(scores)) * hard
    return (
        ce * (1 + hard.float() - ambiguous.float())
        + penalty
        + kl * (0.6 + 1.4 * easy + 0.6 * hard + 1.4 * ambiguous)
    ).mean()


def evidence_features(scores, options):
    """Confidence summaries shared between held-out and deployed decision makers."""
    p = scores.softmax(1)
    top, idx = p.topk(2)
    chosen = options[idx[:, 0]]
    marg = (p[:, :, None] * (options[None] == chosen[:, None])).sum(1)
    return torch.stack(
        (
            torch.ones_like(top[:, 0]),
            top[:, 0],
            top[:, 0] - top[:, 1],
            (p * p.clamp_min(1e-8).log()).sum(1),
            marg.amin(1),
            marg.mean(1),
        ),
        1,
    )


class SupportedRelation:
    """Reserve a fifth state for unsupported or ambiguous temporal operators."""

    def __init__(self, head, links):
        self.head = head
        self.keys = F.normalize(torch.cat(links), dim=-1)
        # Leave one connector out. Treat its nearest distinct match and
        # mixtures across different relations as unsupported evidence.
        similarity = self.keys @ self.keys.T
        distinct = ~torch.eye(len(self.keys), device=self.keys.device, dtype=torch.bool)
        labels = torch.cat([x.new_full((len(x),), i) for i, x in enumerate(links)])
        pairs = torch.triu_indices(len(labels), len(labels), 1, device=labels.device)
        i, j = pairs[:, labels[pairs[0]] != labels[pairs[1]]]
        mixtures = F.normalize(self.keys[i] + self.keys[j], dim=-1)
        negative = torch.maximum(similarity[distinct].amax(), (mixtures @ self.keys.T).amax())
        self.cutoff = (1 + negative.clamp(max=0.99998)) / 2

    def __call__(self, memory, first, last, link, present):
        probs, state = self.head.resolve(memory, first, last, link, present)
        match = (F.normalize(link, dim=-1) @ self.keys.T).amax(-1)
        op = memory.relation(link) + self.head.relation(self.head.shared(link))
        ambiguous = op.softmax(-1).amax(-1) < 0.8
        reject = present & (link.abs().sum(-1) > 0) & ((match < self.cutoff) | ambiguous)
        mask = reject[..., None]
        return probs.masked_fill(mask, 0), torch.cat((state.masked_fill(mask, 0), mask.float()), -1)


def folds(rows, seed):
    # A dossier is one context with five questions. Keep duplicate contexts together.
    key = [json.dumps(r["context"], sort_keys=True) for r in rows]
    groups = sorted(set(key))
    order = np.random.default_rng(seed).permutation(len(groups)) % 5
    lookup = dict(zip(groups, order, strict=True))
    return np.array([lookup[k] for k in key])


def split_change(text, statuses):
    """Extract a free connector between two known status phrases, longest first."""
    if text in statuses:
        return text, "", text
    ordered = sorted(statuses, key=len, reverse=True)
    for old in ordered:
        if not text.startswith(old + " "):
            continue
        rest = text[len(old) + 1 :]
        for new in ordered:
            if rest.endswith(" " + new):
                middle = rest[: -len(new) - 1].strip()
                if middle:
                    return old, middle, new
    return text, "", text
