"""Native cross-fitting and adaptive rollouts for experimental decision models."""

import torch
from torch import nn
from torch.nn import functional as F

from .cascade import ContextStudent
from .foresight import Decision
from .history_fusion import NativeStudent
from .stream_forecast import NextContext


def greedy(first, sequence, bank, codes):
    pred = first(sequence)
    pooled = pred
    for weight in (0.5, 0.25):
        choice = (pred @ bank.T).argmax(-1)
        sequence = torch.cat((sequence[:, 1:], codes[choice, None]), 1)
        pred = first(sequence)
        pooled = pooled + weight * pred
    return F.normalize(pooled, dim=-1)


class NativeNCM(nn.Module):
    """Self-contained native encoder, context predictor and joint decision readout."""

    def __init__(self, origin, tasks):
        super().__init__()
        self.encoder = NativeStudent()
        self.reinject = origin == "scale"
        if self.reinject:
            self.encoder = ContextStudent(self.encoder).requires_grad_(True)
        self.first = NextContext()
        self.head = Decision(tasks)

    def forward(self, task, ids, options, bias, bank, codes):
        segments = self.encoder(ids)
        if self.reinject:
            future = greedy(self.first, segments, bank, codes)
        else:
            future = self.first(segments)
        scores, _ = self.head(task, segments, future, bias, options, False)
        return scores, segments


class Trajectories(nn.Module):
    """Keep distinct first-pair choices until the third pair is predicted."""

    def __init__(self, first):
        super().__init__()
        self.first = first.requires_grad_(False)
        self.gate = nn.Sequential(
            nn.BatchNorm1d(8, affine=False), nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def paths(self, x, bank, codes):
        first = self.first(x)
        top, idx = (first @ bank.T).topk(3)
        w = (top / 0.08).softmax(-1)
        seq = torch.cat((x[:, None, 1:].expand(-1, 3, -1, -1), codes[idx][:, :, None]), 2)
        second = self.first(seq)
        scores = second @ bank.T
        best = scores.argmax(-1)
        seq = torch.cat((seq[:, :, 1:], codes[best][:, :, None]), 2)
        third = self.first(seq)
        tails = torch.stack((second, third), 2)
        single = tails[:, 0]
        mixture = (w[:, :, None, None] * tails).sum(1)
        features = torch.stack(
            (
                top[:, 0],
                top[:, 0] - top[:, 1],
                w[:, 0],
                scores[:, 0].amax(-1),
                mixture[:, 0].norm(dim=1),
                mixture[:, 1].norm(dim=1),
                (best[:, 0, None] != best[:, 1:]).float().mean(1),
                (third[:, 0] * third[:, 1]).sum(1),
            ),
            1,
        )
        return first, single, F.normalize(mixture, dim=-1), features

    def forward(self, x, bank, codes):
        first, single, alternative, signals = self.paths(x, bank, codes)
        use = self.gate(signals).squeeze(1) > 0
        tail = torch.where(use[:, None, None], alternative, single)
        return torch.cat((first[:, None], tail), 1), use

    def pooled(self, x, bank, codes, compact):
        f, use = self(x, bank, codes)
        z = F.normalize(f[:, 0] + 0.5 * f[:, 1] + 0.25 * f[:, 2], dim=1)
        if compact:
            return torch.where(use[:, None], z, f[:, 0])
        return z


def gain_target(single, alternative, y, bank):
    """Reward more hits and higher probability of the observed pair, charging for a switch."""

    def utility(pred):
        logits = pred @ bank.T / 0.08
        p = logits.softmax(-1).gather(-1, y.clamp_min(0)[..., None]).squeeze(-1)
        return (logits.argmax(-1) == y).float() + 0.2 * p

    gain = ((utility(alternative) - utility(single) - 0.002) * (y >= 0)).sum(1)
    return (gain > 0).float(), gain.abs()


def field_distribution(scores, options):
    indicator = F.one_hot(options, num_classes=5).float().flatten(1)
    return (scores.softmax(1) @ indicator).view(-1, 5, 5)


def correction_targets(native, teacher, y, options):
    """Distill E5 field log-odds only where its joint choice repairs a wrong label."""
    a = options[native.argmax(1)]
    b = options[teacher.argmax(1)]
    fix = (a != y) & (b == y)
    old = field_distribution(native, options).clamp_min(1e-6).log()
    new = field_distribution(teacher, options).clamp_min(1e-6).log()
    delta = new - old
    delta = delta - delta.gather(2, a[..., None])
    return fix, delta.clamp(-2, 2) * fix[..., None]


class Specialist(nn.Module):
    """Bounded, field-specific corrections to a frozen tuple decision."""

    def __init__(self, tasks):
        super().__init__()
        self.encode = nn.Sequential(
            nn.LayerNorm(4 * 384), nn.Linear(4 * 384, 96), nn.GELU(), nn.Dropout(0.2)
        )
        self.output = nn.ModuleList(nn.Linear(96, 30) for _ in range(tasks))
        for layer in self.output:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, t, x, future, native, options):
        features = self.encode(torch.cat((x.flatten(1), future), 1))
        raw = self.output[t](features)
        gate = raw[:, :5]
        delta = 2 * torch.tanh(raw[:, 5:].view(-1, 5, 5))
        applied = delta * gate.sigmoid()[..., None]
        fields = torch.arange(5, device=options.device)
        return native + applied[:, fields, options].sum(2), gate, delta


def specialist_loss(scores, gate, delta, native, labels, fix, target):
    gate_loss = F.binary_cross_entropy_with_logits(gate, fix.float(), weight=1 + 7 * fix.float())
    dist = F.smooth_l1_loss(delta, target, reduction="none").mean(-1)
    repair = fix.any(-1)
    ce = F.cross_entropy(scores, labels, reduction="none")
    keep = F.kl_div(scores.log_softmax(1), native.softmax(1), reduction="none").sum(1)
    cost = torch.where(repair, ce, 2 * keep)
    return cost.mean() + 0.3 * gate_loss + ((1 + 7 * fix.float()) * dist).mean()


class RelationIndex:
    """Retrieve operator semantics with distance and margin abstention."""

    def __init__(self, keys, labels, negative):
        # The semantic center only uses the training glossary.
        self.center = keys.mean(0)
        self.keys = F.normalize(keys - self.center, dim=1)
        self.labels = labels
        self.cutoff = self.calibrate(keys, negative)

    def match(self, queries, leave_out=False):
        x = F.normalize(queries - self.center, dim=1)
        similarity = x @ self.keys.T
        if leave_out:
            similarity.fill_diagonal_(-torch.inf)
        scores = torch.stack([similarity[:, self.labels == i].amax(1) for i in range(4)], 1)
        values, indices = scores.topk(2)
        return indices[:, 0], values[:, 0], values[:, 0] - values[:, 1]

    def calibrate(self, keys, negative):
        # Compare known phrases without their own match against uncertain clauses.
        op, sim, gap = self.match(keys, True)
        _, neg_sim, neg_gap = self.match(negative)
        thresholds = []
        for minimum in (0.0, 0.10, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            for margin in (0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3):
                keep = (sim >= minimum) & (gap >= margin)
                wrong = (keep & (op != self.labels)).sum()
                unsafe = ((neg_sim >= minimum) & (neg_gap >= margin)).sum()
                gain = keep.sum() - 5 * wrong - 10 * unsafe
                thresholds.append((int(gain), minimum, margin))
        return max(thresholds + [(0, 2.0, 2.0)])[1:]

    def classify(self, queries):
        op, sim, gap = self.match(queries)
        minimum, margin = self.cutoff
        return op.masked_fill((sim < minimum) | (gap < margin), -1)


def resolve_open(first, last, operator, changed, present):
    """Treat an unresolved change as explicit unknown evidence."""
    from .foresight import resolve

    logits = F.one_hot(operator.clamp_min(0), 4).float() * 30
    prob, state = resolve(first, last, logits, changed, present)
    mask = ((operator < 0) & changed & present)[..., None]
    return prob.masked_fill(mask, 0), torch.cat((state.masked_fill(mask, 0), mask.float()), -1)


class RelationRidge:
    """Five-way semantic classification, including explicitly uncertain examples."""

    def __init__(self, keys, labels, negative):
        train = torch.cat((keys, negative))
        self.center = train.mean(0)
        self.x = F.normalize(train - self.center, dim=1)
        labels = torch.cat((labels, labels.new_full((len(negative),), 4)))
        y = F.one_hot(labels, num_classes=5).float()
        kernel = self.x @ self.x.T
        matrix = kernel + 0.25 * torch.eye(len(kernel), device=kernel.device)
        self.w = torch.linalg.solve(matrix, y)
        # Exact leave-one-out predictions for a fixed centered feature matrix.
        self.inverse = torch.linalg.inv(matrix)
        self.residual = self.w / self.inverse.diagonal()[:, None]
        loo = y - self.residual
        top, idx = loo.topk(2)
        pred = idx[:, 0]
        gains = []
        for margin in (0.0, 0.025, 0.05, 0.10, 0.15, 0.2, 0.3):
            use = (pred != 4) & (top[:, 0] - top[:, 1] >= margin)
            wrong = use & (pred != labels)
            gain = use.sum() - 5 * wrong.sum() - 5 * (wrong & (labels == 4)).sum()
            gains.append((int(gain), margin))
        self.cutoff = max(gains + [(0, float("inf"))])[1]

    def classify(self, queries):
        x = F.normalize(queries - self.center, dim=1)
        top, idx = ((x @ self.x.T) @ self.w).topk(2)
        reject = (idx[:, 0] == 4) | (top[:, 0] - top[:, 1] < self.cutoff)
        return idx[:, 0].masked_fill(reject, -1)


class StableRelation(RelationRidge):
    """Reject if dropping a single glossary item changes the predicted operator."""

    def leave_one_out(self, queries):
        x = F.normalize(queries - self.center, dim=1)
        k = x @ self.x.T
        return (k @ self.w)[:, None] - (k @ self.inverse)[:, :, None] * self.residual[None]

    def classify(self, queries):
        pred = super().classify(queries)
        votes = self.leave_one_out(queries).argmax(-1)
        return pred.masked_fill((votes != pred[:, None]).any(-1), -1)
