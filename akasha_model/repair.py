"""Selective field transfer and single-pass residuals for a compact NCM."""

import torch
from torch import nn
from torch.nn import functional as F


def indicator(options):
    """Tuple to field-value projection for a fixed workflow schema."""
    return F.one_hot(options, 5).flatten(1).float()


def selected_target(anchor, teacher, options, labels, held=None, temperature=2.0):
    """Tilt the compact distribution only on fields supported by correct predictions.

    Labels and optional held-out teacher predictions are used during training only.
    Keep the joint associations learned by the compact and replace the independent
    log marginal terms on trusted fields. This is exact for factorized posteriors.
    """
    target = options[labels]
    trust = options[teacher.argmax(1)] == target
    if held is not None:
        trust = trust & (options[held.argmax(1)] == target)
    table = indicator(options)

    def marginals(scores):
        return ((scores / temperature).softmax(1) @ table).clamp_min(1e-8).log()

    change = (marginals(teacher) - marginals(anchor)) * trust.repeat_interleave(5, dim=1)
    return anchor + temperature * (change @ table.T), trust


class Repair(nn.Module):
    """Add bounded corrections from the compact posterior and optional hidden state."""

    def __init__(self, tasks, latent=False):
        super().__init__()
        self.latent = latent
        width = 25 + 64 if latent else 25
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Dropout(0.2), nn.Linear(32, 30))
            for _ in range(tasks)
        )
        for layer in self.layers:
            nn.init.zeros_(layer[-1].weight)
            nn.init.zeros_(layer[-1].bias)

    def forward(self, t, scores, table, hidden=None):
        p = scores.softmax(1) @ table
        if self.latent:
            p = torch.cat((p, hidden), 1)
        raw = self.layers[t](p)
        delta, gate = raw[:, :25].view(-1, 5, 5), raw[:, 25:].sigmoid()
        offset = delta.tanh() * gate[:, :, None]
        return scores + offset.flatten(1) @ table.T, gate


def repair_loss(out, base, y, options):
    scores, gate = out
    wrong = options[base.argmax(1)] != options[y]
    risk = F.binary_cross_entropy(gate, wrong.float())
    divergence = F.kl_div(scores.log_softmax(1), base.softmax(1), reduction="batchmean")
    return F.cross_entropy(scores, y) + 0.4 * divergence + 0.5 * risk


class Directional(nn.Module):
    """Distinguish a time order from conflict or revocation before selecting the newer side."""

    def __init__(self, width=384):
        super().__init__()
        self.read = nn.Sequential(
            nn.Dropout(0.20), nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 5)
        )

    def forward(self, views):
        raw = self.read(views)
        kind = raw[..., :4].softmax(-1)
        later = raw[..., 4].sigmoid()
        return torch.stack(
            (
                kind[..., 0] * later,
                kind[..., 1],
                kind[..., 2],
                kind[..., 0] * (1 - later),
                kind[..., 3],
            ),
            -1,
        )

    def loss(self, views, y):
        # The same operator must keep its meaning when the status values trade places.
        p = self(views)
        targets = y[:, None].expand(-1, p.shape[1])
        loss = F.nll_loss(p.clamp_min(1e-8).log().transpose(1, 2), targets)
        return loss + 0.5 * F.mse_loss(p[:, 1::2], p[:, 2::2])

    def classify(self, views, quorum):
        p = self(views)
        top, idx = p.mean(1).topk(2)
        pred = idx[:, 0]
        votes = (p.argmax(2) == pred[:, None]).sum(1)
        reject = (pred == 4) | (votes < quorum) | (top[:, 0] - top[:, 1] < 0.15)
        return pred.masked_fill(reject, -1)


def representation(segments, future, hidden):
    return torch.cat((segments.flatten(1), future, F.normalize(hidden, dim=1)), dim=1)


@torch.no_grad()
def project_residual(out, teacher, options, y, ridge=1.0):
    """Fit one linear correction to reliable differences in tempered log marginals."""
    scores, *features = out
    x = representation(*features)
    table = indicator(options)
    trusted = options[teacher.argmax(1)] == options[y]

    def logp(z):
        return ((z / 2).softmax(1) @ table).clamp_min(1e-8).log()

    target = 2 * (logp(teacher) - logp(scores))
    target = target.clamp(-2, 2) * trusted.repeat_interleave(5, 1)
    center = x.mean(0)
    mean = target.mean(0)
    z = x - center
    eye = torch.eye(len(z), device=z.device, dtype=z.dtype)
    weight = z.T @ torch.linalg.solve(z @ z.T + ridge * eye, target - mean)
    return weight, mean - center @ weight


def projected(out, weight, bias, table):
    scores, *features = out
    delta = representation(*features) @ weight + bias
    return scores + delta.clamp(-1, 1) @ table.T
