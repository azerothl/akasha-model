"""Single-filter student. Refinement is used only by the training teacher."""

import torch
from torch import nn
from torch.nn import functional as F

from .concept import Concept
from .hybrid_codes import DIM, Generator
from .robust import consistency


class DetailGenerator(Generator):
    """Quantize the remaining error in option-key space after coarse and fine."""

    def __init__(self, width):
        super().__init__(width, continuous=False)
        self.register_buffer("centres", torch.zeros(64, DIM))
        self.detail = nn.Sequential(nn.Linear(width + DIM, 64), nn.GELU(), nn.Linear(64, 64))

    def projection(self, codes):
        z = self.tokenizer.books[0, codes[0]] + self.tokenizer.books[1, codes[1]]
        return self.tokenizer.decoder(z)

    @torch.no_grad()
    def residual(self, b):
        _, codes, _ = self.tokenizer(b)
        return 4 * (b["keys"] * b["target"].unsqueeze(-1)).sum(1) - self.projection(codes)

    @torch.no_grad()
    def fit_book(self, batches):
        values = torch.cat([self.residual(b) for b in batches])
        centres = values[
            torch.linspace(0, len(values) - 1, len(self.centres), device=values.device).long()
        ]
        for _ in range(20):
            idx = torch.cdist(values, centres).argmin(-1)
            weights = F.one_hot(idx, len(centres)).to(values)
            count = weights.sum(0)[:, None]
            centres = torch.where(count > 0, weights.T @ values / count.clamp_min(1), centres)
        self.centres.copy_(centres)

    @torch.no_grad()
    def targets(self, b):
        _, codes, recon = self.tokenizer(b)
        y = self.projection(codes)
        delta = 4 * (b["keys"] * b["target"].unsqueeze(-1)).sum(1) - y
        idx = torch.cdist(delta, self.centres).argmin(-1)
        logits = ((y + self.centres[idx])[:, None] * b["keys"]).sum(-1)
        return (*codes, idx), recon[-1], logits.masked_fill(~b["marker_mask"], -1e4)

    def forward(self, x, b):
        bias, (coarse, fine) = super().forward(x, b)
        z = self.latent(coarse, 0) + self.latent(fine, 1)
        mask = b["marker_mask"].unsqueeze(-1)
        h = (x * mask).sum(1) / mask.sum(1)
        detail = self.detail(torch.cat([h, z], 1))
        # Average uncertain residuals instead of committing to a noisy third code.
        correction = detail.softmax(-1) @ self.centres
        bias = bias + 0.5 * (correction[:, None] * b["keys"]).sum(-1)
        return bias, (coarse, fine, detail)


class Student(Concept):
    def __init__(self, base, *, authorization=False):
        super().__init__(base, authorization=authorization)
        width = base.encoder.config.hidden_size
        self.generator = DetailGenerator(width)
        self.verifier = nn.Sequential(nn.Linear(25 + width, 48), nn.GELU(), nn.Linear(48, 1))
        self.register_buffer("threshold", torch.tensor(1.0))

    def forward(self, b):
        """One pass over the filter only. Use VerifiedFilter for selective serving."""
        return self.filter(b)[0]

    def filter(self, b):
        x, c = self.encode_context(b)
        logits, codes = self.concept_logits(b, x, c, 1)
        return logits, codes, c

    def verify(self, p, c):
        # Canonical five-field tool schema only.
        return self.verifier(
            torch.cat((p.reshape(-1, 25), c.reshape(-1, 5, c.size(-1)).mean(1)), 1)
        ).flatten()

    def distill(self, b, teacher, codes, *, transfer=0.25):
        logits, generated, _ = self.filter(b)
        target = b["target"]
        correct = (
            (target.gather(1, teacher.argmax(-1, keepdim=True)) > 0).flatten()
            if "valid" in b
            else teacher.argmax(-1) == b["label"]
        )
        soft = F.cross_entropy(logits / 2, (teacher / 2).softmax(-1), reduction="none") * 4
        task = F.cross_entropy(logits, target, reduction="none")
        auxiliary = sum(
            F.cross_entropy(out, idx, reduction="none")
            for out, idx in zip(generated, codes, strict=True)
        )
        loss = task + transfer * soft * correct + 0.04 * auxiliary
        return (b["weight"] * loss).mean() + 0.5 * consistency(logits, b)
