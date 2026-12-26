"""Native E5 student and residual readout for conditional dossier predictions."""

import torch
from torch import nn
from torch.nn import functional as F


class NativeStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(8192, 64, padding_idx=0)
        self.project = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 192), nn.GELU(), nn.Linear(192, 384)
        )

    def forward(self, ids):
        return F.normalize(self.project(self.table(ids).sum(-2)), dim=-1)


def _bounded_bytes(text, width):
    data = b"^" + text.casefold().encode() + b"$"
    if len(data) > width + 2:
        data = data[: width // 2 + 1] + data[-(width + 1 - width // 2) :]
    return data


def pack_trigrams(texts, out):
    """Vectorize byte hashing in a reusable integer staging array."""
    import numpy as np

    if (
        out.ndim != 2
        or out.shape[0] != len(texts)
        or out.dtype.kind not in "iu"
        or out.itemsize < 2
    ):
        raise ValueError("expected an integer matrix with one row per segment")
    out.fill(0)
    for row, text in zip(out, texts, strict=True):
        data = np.frombuffer(_bounded_bytes(text, len(row)), dtype=np.uint8).astype(np.int32)
        row[: len(data) - 2] = 1 + (data[:-2] * 65536 + data[1:-1] * 256 + data[2:]) % 8191


def trigrams(text, width=384):
    data = _bounded_bytes(text, width)
    ids = [
        1 + (a * 65536 + b * 256 + c) % 8191
        for a, b, c in zip(data, data[1:], data[2:], strict=False)
    ]
    return ids + [0] * (width - len(ids))


def readout(memory, vectors):
    logits, support = memory.associate(vectors)
    first, _, last = logits.unbind(1)
    updated, conflict = memory.update(first, last, memory.relation(vectors[:, 1]))
    recalled = memory.semantic(updated @ memory.stable[:6])
    return torch.cat(
        (
            vectors.mean(1),
            vectors[:, 2] - vectors[:, 0],
            logits.softmax(-1).flatten(1),
            support,
            recalled,
            conflict[:, None],
        ),
        1,
    )


class Fusion(nn.Module):
    def __init__(self, options, width):
        super().__init__()
        self.register_buffer("options", options.clone())
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.head = nn.Sequential(
            nn.Linear(width, 48), nn.GELU(), nn.Dropout(0.2), nn.Linear(48, 25)
        )

    def forward(self, x, prior):
        correction = self.head(((x - self.mean) / self.std).clamp(-5, 5)).reshape(-1, 5, 5)
        return prior + self.scale * correction[
            :, torch.arange(5, device=x.device), self.options
        ].sum(-1)
