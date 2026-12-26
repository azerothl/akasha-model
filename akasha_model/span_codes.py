"""Conditional next-concept training on 16-byte spans."""

import torch
from torch import nn
from torch.nn import functional as F


class SpanTokenizer(nn.Module):
    """Residual vector quantization with parallel widths 1, 4 and 16."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Embedding(261, 16), nn.Linear(16, 16))
        self.books = nn.Parameter(torch.randn(3, 64, 16) * 0.2)
        self.decode = nn.Linear(16, 261)

    def forward(self, target):
        z = self.encode(target)
        total = torch.zeros_like(z)
        loss = z.new_zeros(())
        labels = []
        for i, width in enumerate((1, 4, 16)):
            r = (z - total.detach()).reshape(len(z), width, -1, 16).mean(2)
            book = self.books[i]
            idx = (book.square().sum(-1) - 2 * r @ book.T).argmin(-1)
            labels.append(idx)
            q = book[idx]
            loss = loss + F.mse_loss(q, r.detach()) + 0.25 * F.mse_loss(r, q.detach())
            total = total + (r + (q - r).detach()).repeat_interleave(16 // width, 1)
            logits = self.decode(total)
            loss = loss + F.cross_entropy(logits.flatten(0, 1), target.flatten())
        return loss, labels, logits


class SpanGenerator(nn.Module):
    def __init__(self, encoder, tokenizer):
        super().__init__()
        self.encoder = encoder
        self.tokenizer = tokenizer.requires_grad_(False)
        self.position = nn.Parameter(torch.randn(16, 32) * 0.1)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 64)) for _ in range(3)
        )

    def forward(self, prefix):
        h = self.encoder(prefix, prefix.ne(0)).last_hidden_state
        state = h[:, -1:] + self.position
        z = h.new_zeros(len(h), 16, 16)
        predictions = []
        for i, width in enumerate((1, 4, 16)):
            x = torch.cat([state, z], -1).reshape(len(h), width, -1, 48).mean(2)
            logits = self.heads[i](x)
            predictions.append(logits)
            p = logits.softmax(-1)
            hard = F.one_hot(p.argmax(-1), 64).to(p)
            code = (p + (hard - p).detach()) @ self.tokenizer.books[i]
            z = z + code.repeat_interleave(16 // width, 1)
        return predictions, self.tokenizer.decode(z)
