"""Sparse multilingual subword encoder for the customer evidence vector."""

import re
from dataclasses import dataclass
from zlib import crc32

import numpy as np

from .dialogue import Dialogue
from .dispatch import facts
from .ledger import GROUPS, SUPPORT

SIZE = 16384
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def tokens(text):
    words = WORD.findall(text.casefold())[:120]
    ids = set()
    for word in words:
        s = ("^" + word + "$").encode()
        ids.add(1 + crc32(s) % SIZE)
        ids.update(1 + crc32(s[j : j + 3]) % SIZE for j in range(len(s) - 2))
    return [0, *sorted(ids)]


def fit_encoder(texts, targets, topic_texts, topics):
    """Fit on paired lexical evidence and on a separate five-topic auxiliary task."""
    import torch
    from torch.nn import functional as F

    bags = [tokens(t) for t in texts + topic_texts]
    n = len(texts)
    flat = torch.tensor([i for bag in bags for i in bag], dtype=torch.long)
    sizes = torch.tensor([len(b) for b in bags])
    offsets = sizes.cumsum(0) - sizes
    y = torch.tensor(np.asarray(targets), dtype=torch.float32)
    topic = torch.tensor(topics)
    weight = torch.zeros(SIZE + 1, len(GROUPS) + 5, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        score = F.embedding_bag(flat, weight, offsets, mode="sum") / sizes.sqrt()[:, None]
        hints = F.binary_cross_entropy_with_logits(score[:n, :-5], y, reduction="sum")
        intent = F.cross_entropy(score[n:, -5:], topic, reduction="sum")
        loss = (
            hints + intent + 0.045 * weight[1:].square().sum() + 0.0005 * weight[0].square().sum()
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach().numpy()


@dataclass
class Language:
    weights: np.ndarray
    dialogue: Dialogue
    topic_weight: float = 0.3

    def predict(self, s):
        ids = tokens(s)
        scores = self.weights[ids].sum(0) / len(ids) ** 0.5
        probs = 1 / (1 + np.exp(-np.clip(scores[:-5], -25, 25)))
        z = scores[-5:]
        topic = np.exp(z - z.max())
        return probs, topic / topic.sum()

    def __call__(self, row, ranker):
        if row["workflow"] != SUPPORT:
            selected = ranker.filter(row)
            return selected, facts(selected)
        selected = self.dialogue.filter(row, ranker)
        x = facts(selected)
        messages = [
            m["text"] for m in selected["context"]["thread"] if m.get("role") != "agent"
        ] or [""]
        for j, s in enumerate((" ".join(messages), messages[-1])):
            clues, topic = self.predict(s)
            start = 1 + j * (len(GROUPS) + 3)
            clues[:5] = (1 - self.topic_weight) * clues[:5] + self.topic_weight * topic
            x[start : start + len(GROUPS)] = clues.tolist()
        return selected, x


PT_CLUES = {
    "conta": "account",
    "senha": "password",
    "acesso": "access",
    "pagamento": "payment",
    "fatura": "invoice",
    "cobrança": "charge",
    "entrega": "delivery",
    "encomenda": "parcel",
    "reembolso": "refund",
    "devolução": "return",
    "erro": "error",
    "falha": "failure",
    "amanhã": "tomorrow",
    "hoje": "today",
    "obrigado": "thanks",
    "cancelar": "cancel",
    "gerente": "manager",
    "imediatamente": "immediately",
    "novamente": "again",
}
PT_WORDS = re.compile(r"\b(?:" + "|".join(PT_CLUES) + r")\b", re.I)


@dataclass
class Anchored:
    """Combine the learned clues with high-precision lexical matches, after role resolution."""

    language: Language

    def __call__(self, row, ranker):
        from .dialogue import LEXICON, normalize

        selected, x = self.language(row, ranker)
        lang = row.get("locale")
        if row["workflow"] != SUPPORT or lang not in (*LEXICON, "pt"):
            return selected, x

        def lexical(m):
            if lang == "pt":
                return dict(
                    m, text=PT_WORDS.sub(lambda v: PT_CLUES[v.group().casefold()], m["text"])
                )
            return normalize(dict(m, lang=lang))

        thread = [lexical(m) for m in selected["context"]["thread"]]
        hints = facts(dict(selected, context=dict(selected["context"], thread=thread)))
        for start in (1, 1 + len(GROUPS) + 3):
            for i in range(start, start + len(GROUPS)):
                if hints[i]:
                    x[i] = 1.0
        return selected, x
