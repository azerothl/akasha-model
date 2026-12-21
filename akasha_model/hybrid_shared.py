"""Linked questions on top of the existing reusable byte state."""

import torch
from torch import nn

from .hybrid import links


class LinkedState(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.mix = nn.MultiheadAttention(base.embedding.embedding_dim, 1, batch_first=True)

    def forward(self, batch, examples, groups, encoded=None):
        """Use groups per request. Reuse only the matching host-prepared state."""
        scopes = [
            ([q["id"] for q in e.questions], g) for e, g in zip(examples, groups, strict=True)
        ]
        ids = links(scopes).to(self.base.embedding.weight.device)
        if encoded is None:
            encoded = self.base.encode_states(batch["states"], choice="choice" in batch)
        if ids.size(1) == 1:
            return self.base.forward_encoded(batch, encoded)
        context, hist = encoded
        kinds = [k for k in ("choice", "score", "noul") if k in batch]
        order = [(i, q["type"]) for i, e in enumerate(examples) for q in e.questions]
        bases = []
        indices = []
        for kind in kinds:
            rows = [j for j, (_, k) in enumerate(order) if k == kind]
            if batch[kind]["state_indices"].tolist() != [order[j][0] for j in rows]:
                raise ValueError("state scope mismatch")
            indices.extend(rows)
            bases.append(self.base._base(context, batch[kind]))
        # Untangle the collator's type-major order before applying request-local links.
        idx = torch.tensor(indices, device=ids.device)
        x = torch.cat(bases)[idx.argsort()]
        neighbours = x[ids.clamp_min(0)]
        message = self.mix(
            x[:, None], neighbours, neighbours, key_padding_mask=ids < 0, need_weights=False
        )[0][:, 0]
        x = x + message * (ids.ge(0).sum(1) > 1)[:, None]
        mixed = x[idx].split([len(v) for v in bases])
        return self.base.score_bases(batch, dict(zip(kinds, mixed, strict=True)), hist)
