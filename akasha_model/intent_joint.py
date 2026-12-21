"""Native intent embedding for latent NCM interactions and suffix screening."""

import re
from zlib import crc32

import torch
from torch import nn

from .latent_joint import Interactions


def intent_ids(text, length=96):
    tokens = re.findall(r"\w+", text.casefold())
    terms = ["w:" + t for t in tokens] + [
        "b:" + a + " " + b for a, b in zip(tokens, tokens[1:], strict=False)
    ]
    for word in tokens:
        w = "^" + word + "$"
        terms.extend("t:" + w[i : i + 3] for i in range(len(w) - 2))
    if len(terms) > length:
        terms = terms[: length // 2] + terms[-(length - length // 2) :]
    return [1 + crc32(s.encode()) % 8191 for s in terms] + [0] * (length - len(terms))


class IntentJoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(8192, 32, padding_idx=0)
        nn.init.normal_(self.words.weight, std=0.05)
        with torch.no_grad():
            self.words.weight[0].zero_()
        self.semantic = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 32), nn.GELU())
        self.intent = nn.Linear(32, 6)
        self.net = Interactions()

    def encode(self, ids):
        return self.semantic(self.words(ids).sum(1))

    def forward(self, p, z, c, ids, strength=1.0):
        h = self.encode(ids)
        return self.net(p, z, c + strength * h), self.intent(h)
