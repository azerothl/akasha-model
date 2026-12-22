"""Structure-preserving transfer from a corrected teacher to the standalone compact NCM."""

from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

from .branch import NativeNCM

PAIRS = tuple(combinations(range(5), 2))


def pair_indices(options):
    """For each tuple, identify one of 25 possible states per field pair."""
    return torch.stack([options[:, i] * 5 + options[:, j] for i, j in PAIRS])


def pair_distributions(scores, indices):
    p = scores.softmax(1)
    values = p[:, None, :].expand(-1, len(PAIRS), -1)
    return p.new_zeros(len(p), len(PAIRS), 25).scatter_add(2, indices.expand_as(values), values)


def hidden(head, segments, future):
    z = head.shared(torch.cat((segments, future[:, None]), 1))
    return head.read(z.flatten(1))


class Transfer(nn.Module):
    """Reuse the compact head and learn dossier-specific pair corrections."""

    def __init__(self, tasks, structural):
        super().__init__()
        self.net = NativeNCM("compact", tasks)
        self.pair = (
            nn.ModuleList(nn.Linear(64, len(PAIRS) * 25) for _ in range(tasks))
            if structural
            else None
        )
        if self.pair is not None:
            for layer in self.pair:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, t, ids, options, bias, indices):
        net = self.net
        x = net.encoder(ids)
        future = net.first(x)
        h = hidden(net.head, x, future)
        fields = net.head.output[t](h).view(-1, 5, 5)
        scores = bias + fields[:, torch.arange(5, device=ids.device), options].sum(2)
        if self.pair is not None:
            table = self.pair[t](h).view(-1, len(PAIRS), 25)
            scores = scores + 0.25 * table.gather(2, indices[None].expand(len(h), -1, -1)).sum(1)
        return scores, x, future, h


def distillation(out, teacher, y, indices, kind, align):
    scores, x, future, h = out
    if kind == "ce":
        return F.cross_entropy(scores, y)
    if kind not in ("soft", "pairs", "structure"):
        raise ValueError(f"unknown transfer objective {kind}")
    target, segments, context, latent = teacher
    loss = 0.3 * F.cross_entropy(scores, y)
    loss = loss + 4 * F.kl_div(
        (scores / 2).log_softmax(1), (target / 2).softmax(1), reduction="batchmean"
    )
    if kind != "soft":
        p = pair_distributions(scores, indices)
        q = pair_distributions(target, indices)
        loss = loss + 0.5 * F.kl_div(p.clamp_min(1e-8).log(), q, reduction="batchmean") / len(PAIRS)
    if kind == "structure":

        def distance(a, b):
            return 1 - F.cosine_similarity(a, b, dim=-1).mean()

        loss = (
            loss
            + 0.5 * distance(x, segments)
            + 0.5 * distance(future, context)
            + distance(align(h), latent)
        )
    return loss


class TemporalMetric(nn.Module):
    """Project multilingual operators into a supervised contrastive space."""

    def __init__(self, width=384):
        super().__init__()
        self.project = nn.Sequential(nn.Dropout(0.20), nn.Linear(width, 64, bias=False))
        self.centers = nn.Parameter(torch.randn(5, 64))

    def forward(self, x):
        z = F.normalize(self.project(x), dim=1)
        return z, z @ F.normalize(self.centers, dim=1).T

    def loss(self, x, y):
        z, sim = self(x)
        diagonal = torch.eye(len(x), dtype=torch.bool, device=x.device)
        positives = (y[:, None] == y[None, :]) & ~diagonal
        scores = (z @ z.T / 0.1).masked_fill(diagonal, -1e4)
        # Contrast other formulations of the same operator against all other classes.
        per = -(scores.log_softmax(1) * positives).sum(1) / positives.sum(1).clamp_min(1)
        return per.mean() + F.cross_entropy(sim / 0.1, y)

    def classify(self, x, margin):
        _, sim = self(x)
        top, idx = sim.topk(2)
        reject = (idx[:, 0] == 4) | (top[:, 0] - top[:, 1] < margin)
        return idx[:, 0].masked_fill(reject, -1)


class LocalSupport:
    """Require independent local evidence for the predicted temporal relation."""

    def __init__(self, metric, index, keys, negative):
        self.metric = metric
        self.index = index
        labels = index.labels
        op, _, gap = index.match(keys, leave_out=True)
        other, _, margin = index.match(negative)
        # Exclude every leave-one-out mistake and every known uncertain phrase.
        self.limit = torch.stack(
            [
                torch.cat(
                    (gap[(op == i) & (op != labels)], margin[other == i], gap.new_zeros(1))
                ).amax()
                for i in range(4)
            ]
        )

    def classify(self, x):
        pred = self.metric.classify(x)
        op, _, gap = self.index.match(x)
        return pred.masked_fill((op != pred) | (gap <= self.limit[op]), -1)
