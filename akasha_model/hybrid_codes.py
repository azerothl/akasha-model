"""Two-scale residual codes for sets of typed decisions."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

DIM = 16


def semantic_key(kind, name):
    """Stable option representation, independent of display order or vocabulary."""
    raw = hashlib.sha256(f"{kind}\0{name}".encode()).digest()
    return torch.tensor([(v - 127.5) / 127.5 for v in raw[:DIM]])


def group_mean(values, links):
    valid = (links >= 0).unsqueeze(-1)
    return (values[links.clamp_min(0)] * valid).sum(1) / valid.sum(1)


class Tokenizer(nn.Module):
    def __init__(self, continuous=False):
        super().__init__()
        self.continuous = continuous
        self.encoder = nn.Linear(DIM, DIM)
        self.decoder = nn.Linear(DIM, DIM)
        self.books = nn.Parameter(torch.randn(2, 16, DIM) * 0.15, requires_grad=not continuous)

    def quantize(self, z, level):
        if self.continuous:
            return z, z, z.new_zeros(())
        book = self.books[level]
        ids = (z[:, None] - book).square().sum(-1).argmin(-1)
        q = book[ids]
        penalty = F.mse_loss(q, z.detach()) + 0.25 * F.mse_loss(z, q.detach())
        return z + (q - z).detach(), ids, penalty

    def decode(self, z, b):
        logits = (self.decoder(z)[:, None] * b["keys"]).sum(-1)
        return logits.masked_fill(~b["marker_mask"], -1e4)

    def forward(self, b):
        z = self.encoder((b["keys"] * b["target"].unsqueeze(-1)).sum(1))
        coarse, c0, l0 = self.quantize(group_mean(z, b["links"]), 0)
        fine, c1, l1 = self.quantize(z - coarse.detach(), 1)
        logits = [self.decode(x, b) for x in (coarse, coarse + fine)]
        loss = sum(F.cross_entropy(x, b["target"]) for x in logits) + l0 + l1
        return loss, (c0, c1), logits


class Generator(nn.Module):
    def __init__(self, width, continuous):
        super().__init__()
        self.tokenizer = Tokenizer(continuous)
        self.coarse = nn.Linear(width, DIM)
        self.fine = nn.Linear(width + DIM, DIM)

    def latent(self, logits, i):
        if self.tokenizer.continuous:
            return logits
        p = logits.softmax(-1)
        hard = F.one_hot(p.argmax(-1), p.size(-1)).to(p)
        return (p + (hard - p).detach()) @ self.tokenizer.books[i]

    def forward(self, x, b):
        mask = b["marker_mask"].unsqueeze(-1)
        h = (x * mask).sum(1) / mask.sum(1)
        first = self.coarse(group_mean(h, b["links"]))
        z = self.latent(first, 0)
        second = self.fine(torch.cat((h, z), 1))
        # Never condition on a teacher code, even when training the generator.
        return self.tokenizer.decode(z + self.latent(second, 1), b), (first, second)

    def supervision(self, predicted, b):
        with torch.no_grad():
            _, targets, _ = self.tokenizer(b)
        criterion = F.mse_loss if self.tokenizer.continuous else F.cross_entropy
        return sum(criterion(out, target) for out, target in zip(predicted, targets, strict=True))


def pretrain(tokenizer, batches, steps=160):
    opt = torch.optim.AdamW(tokenizer.parameters(), lr=0.01)
    for step in range(steps):
        loss, _, _ = tokenizer(batches[step % len(batches)])
        opt.zero_grad()
        loss.backward()
        opt.step()
    tokenizer.requires_grad_(False)


@torch.no_grad()
def reconstruction(tokenizer, b):
    _, codes, logits = tokenizer(b)
    result = {
        "accuracy": [
            float((b["target"].gather(1, x.argmax(1, keepdim=True)) > 0).float().mean())
            for x in logits
        ]
    }
    if not tokenizer.continuous:
        hist = [torch.bincount(c.cpu(), minlength=16) for c in codes]
        result["used"] = [int((h > 0).sum()) for h in hist]
        result["largest_share"] = [float(h.max() / h.sum()) for h in hist]
    return result
