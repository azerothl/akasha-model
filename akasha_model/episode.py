"""Experimental factorized next-context prediction and demonstration memory."""

import torch
from torch import nn
from torch.nn import functional as F


def factor_targets(y):
    # Operation, time/account constraints, then write/monetary consequences.
    return torch.stack((y[:, 0], 2 * y[:, 2] + y[:, 4], 2 * y[:, 1] + y[:, 3]), 1)


class Factors(nn.Module):
    """Three four-way concepts. Only predicted upstream concepts reach later heads."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.LayerNorm(32 + 32 + 96), nn.Linear(160, 96), nn.GELU(), nn.Dropout(0.1)
        )
        self.heads = nn.ModuleList(nn.Linear(32 + i * 4, 4) for i in range(3))

    def forward(self, h, c, z):
        parts = self.stem(torch.cat((h, c, z.mean(1)), 1)).reshape(-1, 3, 32)
        logits = []
        for i, head in enumerate(self.heads):
            logits.append(head(torch.cat([parts[:, i]] + [a.softmax(1) for a in logits], 1)))
        return torch.stack(logits, 1), F.normalize(parts, dim=-1)

    def loss(self, x, y, domains):
        logits, hidden = self(*x)
        labels = factor_targets(y)
        # Match examples sharing a concept across domains and separate mismatches.
        same = labels[:, None, :] == labels[None, :, :]
        cross = domains[:, None] != domains[None, :]
        sim = torch.einsum("ifh,jfh->ijf", hidden, hidden)
        cost = torch.where(same, 1 - sim, F.relu(sim - 0.2))
        return (
            F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            + 0.25 * (cost * cross[..., None]).mean()
        )


def concept_scores(logits, options):
    labels = factor_targets(options)
    return logits.log_softmax(-1)[:, torch.arange(3, device=options.device), labels].sum(-1)


def sparse_terms(ids):
    out = torch.zeros(len(ids), 8192, device=ids.device)
    out.scatter_add_(1, ids, torch.ones_like(ids, dtype=out.dtype))
    out[:, 0] = 0
    return out.clamp_max_(1.0)


def similarities(query, support):
    # Raw terms, incoming NCM state, per-factor latent representations.
    terms, h, concepts = query
    keys, g, factors = support
    return torch.cat(
        (
            (terms @ keys.T)[..., None],
            (h @ g.T)[..., None],
            torch.einsum("ifd,jfd->ijf", concepts, factors),
        ),
        2,
    )


def memory(scores, similarity, labels, weight):
    """Combine the query prior with attention over labelled demonstration tuples."""
    attn = (similarity @ weight[:-1]).softmax(1)
    votes = attn @ F.one_hot(labels, num_classes=scores.size(-1)).float()
    return torch.lerp(scores.softmax(1), votes, weight[-1].sigmoid())


def uncertainty(probs):
    """Features for rejection. The first dimension indexes independent predictors."""
    p = probs.mean(0)
    top = p.topk(2).values
    votes = probs.argmax(-1)
    dissent = (votes != p.argmax(1)).float().mean(0)
    return torch.stack(
        (
            1 - top[:, 0],
            1 - top[:, 0] + top[:, 1],
            dissent,
            (probs - p).abs().sum(2).mean(0),
            -(p * p.clamp_min(1e-8).log()).sum(1),
        ),
        1,
    )
