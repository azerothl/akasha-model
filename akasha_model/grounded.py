"""Source-aware features and option-conditioned residual concepts."""

import re
from zlib import crc32

import torch
from torch import nn
from torch.nn import functional as F

from .distilled import DetailGenerator, Student
from .hybrid_codes import DIM, Generator
from .robust import consistency


def provenance(state):
    """Fixed-width path, speaker and turn-distance features for JSON contexts."""
    terms = []

    def visit(value, path):
        if isinstance(value, dict):
            for k, v in sorted(value.items()):
                visit(v, path + "." + k)
        elif isinstance(value, list):
            for age, v in enumerate(reversed(value)):
                role = v.get("role", "") if isinstance(v, dict) else ""
                visit(v, f"{path}/{role}/{min(age, 3)}")
        else:
            for word in re.findall(r"[\w.-]+", str(value).casefold())[:48]:
                terms.append(1 + crc32(f"{path}={word}".encode()) % 4095)

    visit(state, "")
    if len(terms) > 128:
        terms = terms[:64] + terms[-64:]
    return torch.tensor(terms + [0] * (128 - len(terms)), dtype=torch.long)


class MenuDetail(DetailGenerator):
    """Score residual codes against the options and the two predicted levels."""

    def __init__(self, width):
        super().__init__(width)
        self.vote = nn.Linear(width, 1)
        self.compatibility = nn.Sequential(
            nn.Linear(width + DIM * 2, 96), nn.GELU(), nn.Linear(96, 64)
        )
        nn.init.zeros_(self.compatibility[-1].weight)
        nn.init.zeros_(self.compatibility[-1].bias)

    def forward(self, x, b):
        bias, (coarse, fine) = Generator.forward(self, x, b)
        z = self.latent(coarse, 0) + self.latent(fine, 1)
        mask = b["marker_mask"]
        h = (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        scores = self.vote(x).squeeze(-1) + 0.2 * bias
        weights = scores.masked_fill(~mask, -1e4).softmax(-1)
        key = (weights[..., None] * b["keys"]).sum(1)
        delta = 4 * key - self.tokenizer.decoder(z)
        prior = 2 * delta @ self.centres.T - self.centres.square().sum(-1)
        detail = (
            self.detail(torch.cat([h, z], 1))
            + 0.08 * prior
            + self.compatibility(torch.cat([h, z, key], 1))
        )
        correction = detail.softmax(-1) @ self.centres
        return bias + 0.5 * (correction[:, None] * b["keys"]).sum(-1), (coarse, fine, detail)


class Grounded(Student):
    def __init__(self, base, *, authorization=False):
        super().__init__(base, authorization=authorization)
        width = base.encoder.config.hidden_size
        self.generator = MenuDetail(width)
        self.sources = nn.Embedding(4096, width, padding_idx=0)
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def encode_context(self, b):
        x, c = super().encode_context(b)
        if "source" in b:
            c = c + self.project(self.sources(b["source"]).sum(1))
        return x, c


def objective(m, b, codes):
    logits, pred, _ = m.filter(b)
    task = F.cross_entropy(logits, b["target"])
    auxiliary = sum(
        F.cross_entropy(out, idx) * w
        for w, out, idx in zip((0.025, 0.025, 0.16), pred, codes, strict=True)
    )
    return task + auxiliary + 0.5 * consistency(logits, b)
