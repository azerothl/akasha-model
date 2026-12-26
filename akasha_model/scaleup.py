"""Training objectives for counterfactual updates and selective teacher corrections."""

import random

import torch
from torch.nn import functional as F


def correction_weights(teacher, baseline, target):
    """Emphasize proven corrections. Never imitate a teacher that breaks a correct decision."""
    right = teacher.argmax(-1) == target
    student_ok = baseline.argmax(-1) == target
    gain = (teacher.log_softmax(1) - baseline.log_softmax(1)).gather(1, target[:, None]).flatten()
    win = right & ~student_ok
    w = 1 + win.float() * (3 + gain.clamp(0, 3))
    return w.masked_fill(student_ok & ~right, 0), win


def distill(scores, teacher, baseline, target, focus):
    kl = F.kl_div(scores.log_softmax(1), teacher.softmax(1), reduction="none").sum(1)
    if not focus:
        return kl.mean()
    w, win = correction_weights(teacher, baseline, target)
    rival = baseline.argmax(1)
    gap = scores.gather(1, target[:, None]) - scores.gather(1, rival[:, None])
    margin = (F.relu(0.35 - gap.flatten()) * win).sum() / win.sum().clamp_min(1)
    return (w * kl).sum() / w.sum().clamp_min(1) + 0.1 * margin


def counterfactual_loss(memory, first, last, links, label):
    """Compare the same facts in both orders. Withdrawals only supervise the relation."""
    a, b = memory.associate(first)[0], memory.associate(last)[0]
    op = memory.relation(links)
    # Links are ordered as correction, simultaneous, withdrawal, retrospective.
    rel = torch.arange(4, device=op.device).expand(op.shape[0], -1)
    loss = F.cross_entropy(op.flatten(0, 1), rel.flatten())
    x, y = F.one_hot(label, 6).float(), F.one_hot(label ^ 1, 6).float()
    for left, right, old, new in ((a, b, x, y), (b, a, y, x)):
        state, conflict = memory.update(left[:, None], right[:, None], op)
        expected = torch.stack((new, (old + new) / 2, old), 1)
        loss = loss - (expected * state[:, [0, 1, 3]].clamp_min(1e-8).log()).sum(-1).mean()
        loss = loss + F.mse_loss(conflict, (rel == 1).float())
    _, same = memory.update(a, a, op[:, 1])
    return loss / 2 + same.square().mean()


def schedule(lengths, seed, width=512):
    rng = torch.Generator().manual_seed(seed)
    batches = [
        (k, ix)
        for k, n in enumerate(lengths)
        for ix in torch.randperm(n, generator=rng).split(width)
    ]
    random.Random(seed).shuffle(batches)
    return batches
