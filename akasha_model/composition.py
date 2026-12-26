"""Field-specific demonstration retrieval and empirical selective routing."""

import torch
from torch.nn import functional as F


def field_votes(sim, labels, weights, k=16):
    # Each field selects its own examples from the same unlabelled index.
    values, idx = (sim @ weights.T).transpose(1, 2).topk(k)
    fields = torch.arange(labels.size(1), device=labels.device)
    selected = labels[idx, fields[None, :, None]]
    return (values.softmax(-1)[..., None] * selected).sum(2)


def independent(fields, options):
    i = torch.arange(fields.size(1), device=fields.device)
    return fields.clamp_min(1e-12).log()[:, i, options].sum(-1).softmax(1)


def routing_features(probs):
    # [query, expert, tuple]
    top = probs.topk(2).values
    votes = probs.argmax(2)
    agree = (votes[:, :, None] == votes[:, None, :]).float().mean(-1)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
    return torch.stack((top[:, :, 0], top[:, :, 1], entropy, agree), -1)


def route(probs, params):
    x = routing_features(probs)
    mu, std, w, b = params
    risk = (((x - mu) / std * w).sum(-1) + b).sigmoid()
    score, idx = risk.min(1)
    return probs[torch.arange(len(idx), device=idx.device), idx], score, idx


def fit_router(probs, targets):
    x = routing_features(probs.detach())
    errors = (probs.argmax(-1) != targets[:, None]).float()
    mu = x.mean(0)
    std = x.std(0).clamp_min(0.05)
    z = (x - mu) / std
    w = torch.zeros_like(mu, requires_grad=True)
    b = torch.zeros_like(mu[:, 0], requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.08)
    for _ in range(120):
        loss = (
            F.binary_cross_entropy_with_logits((z * w).sum(-1) + b, errors)
            + 0.01 * w.square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return mu, std, w.detach(), b.detach()


def cutoff(risk, errors, limit=0.05, minimum=20):
    """Maximal empirical coverage including all ties. Fail closed if infeasible."""
    values, order = risk.sort()
    n = torch.arange(1, len(values) + 1, device=risk.device)
    allowed = (errors[order].float().cumsum(0) <= limit * n) & (n >= minimum)
    allowed[:-1] &= values[:-1] < values[1:]
    return values.masked_fill(~allowed, -1).max()
