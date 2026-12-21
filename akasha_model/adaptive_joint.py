"""Experimental joint vs latent decision selection and risk calibration."""

import torch
from torch.nn import functional as F

from .latent_joint import predict_tuple


def proposals(d, p, z, c, net, w, scale):
    return from_correction(d, p, z, c, net(p, z, c), w, scale)


def from_correction(d, p, z, c, correction, w, scale):
    y0, t0 = d.decode(d.scores(p), w)
    y1, t1 = predict_tuple(d, p, correction, w, scale)
    pred = torch.stack((y0, y1), 1)
    mass = torch.stack((t0, t1), 1)
    margin = p.topk(2, -1).values
    differences = (y0 != y1).float()
    # Only evidence and predicted distributions are visible to the selector.
    features = torch.cat(
        (
            mass.clamp(1e-6, 1 - 1e-6).logit(),
            differences,
            margin[:, :, 0] - margin[:, :, 1],
            F.normalize(c),
            z.amax(-1),
        ),
        1,
    )
    return pred, mass, features


def fit_selector(features, pred, y):
    # Ridge regression on the paired difference in observed utility.
    hit = pred == y[:, None]
    utility = hit.all(-1).float() + 0.25 * hit.float().mean(-1)
    target = utility[:, 1] - utility[:, 0]
    mean = features.mean(0)
    std = features.std(0, unbiased=False).clamp_min(0.1)
    x = (features - mean) / std
    w = torch.linalg.solve(
        x.T @ x + len(x) * torch.eye(x.size(1), device=x.device), x.T @ (target - target.mean())
    )
    return mean, std, w, target.mean()


def select(proposal, params):
    pred, mass, x = proposal
    mean, std, w, b = params
    use = (x - mean) / std @ w + b > 0
    return (
        torch.where(use[:, None], pred[:, 1], pred[:, 0]),
        torch.where(use, mass[:, 1], mass[:, 0]),
        use,
    )


def finite_cutoff(risks, coverage):
    """Split conformal rejection threshold for a target marginal retention."""
    import math

    if not 0 < coverage < 1 or not len(risks) or not torch.isfinite(risks).all():
        raise ValueError("invalid calibration set or coverage")
    k = math.ceil((len(risks) + 1) * coverage)
    return risks.kthvalue(k).values if k <= len(risks) else risks.new_tensor(1.0)


def monotone_success(mass, correct):
    """Bound the logistic slope. Optimize the intercept by monotone bisection."""
    x = mass.double().clamp(1e-7, 1 - 1e-7).logit()
    y = correct.double()
    slopes = torch.linspace(0.0, 3.0, 121, device=x.device, dtype=x.dtype)
    z = slopes[:, None] * (x - x.mean())
    lo = torch.full_like(slopes, -64.0)
    hi = -lo
    for _ in range(32):
        mid = (lo + hi) * 0.5
        grad = ((z + mid[:, None]).sigmoid() - y).sum(1) + 0.25 * mid
        lo = torch.where(grad < 0, mid, lo)
        hi = torch.where(grad < 0, hi, mid)
    b = (lo + hi) * 0.5
    loss = F.binary_cross_entropy_with_logits(z + b[:, None], y.expand_as(z), reduction="none").sum(
        1
    )
    best = (loss + 0.125 * b.square() + 0.5 * slopes.square()).argmin()
    return torch.stack([slopes[best], b[best] - slopes[best] * x.mean()]).float()


def unfamiliarity(ids, reference):
    """Distance to the nearest training text using inverse frequency weighted terms."""

    def counts(tokens):
        x = torch.zeros((len(tokens), 8192), device=tokens.device)
        x.scatter_add_(1, tokens, torch.ones_like(tokens, dtype=x.dtype))
        x[:, 0] = 0
        return x.clamp_max_(1.0)

    train = counts(reference)
    weights = ((1 + len(train)) / (1 + train.sum(0))).log()
    return 1 - (F.normalize(counts(ids) * weights) @ F.normalize(train * weights).T).amax(1)
