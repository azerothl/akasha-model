"""Chronological, constrained inference of all speakers in a support thread."""

import math
import re
from dataclasses import dataclass

import numpy as np

from .turns import Speaker, indices

ROLES = ("agent", "customer")
# Optional lexical hints, activated only for explicitly tagged messages.
LEXICON = {
    "fr": {
        "connexion": "login",
        "compte": "account",
        "accès": "access",
        "facture": "invoice",
        "paiement": "payment",
        "colis": "parcel",
        "livraison": "delivery",
        "remboursement": "refund",
        "rembourser": "reimburse",
        "panne": "crash",
        "erreur": "error",
        "aujourd’hui": "today",
        "demain": "tomorrow",
        "immédiatement": "immediately",
        "merci": "thanks",
        "encore": "again",
        "responsable": "manager",
        "humain": "human",
        "inadmissible": "unacceptable",
        "résilier": "cancel",
        "frustrant": "frustrating",
        "votre": "your",
        "pouvez": "can you",
        "notre": "our",
        "mon": "my",
    },
    "es": {
        "cuenta": "account",
        "contraseña": "password",
        "acceso": "access",
        "factura": "invoice",
        "pago": "payment",
        "paquete": "package",
        "entrega": "delivery",
        "reembolso": "refund",
        "devolución": "return",
        "falla": "crash",
        "hoy": "today",
        "mañana": "tomorrow",
        "inmediatamente": "immediately",
        "gracias": "thanks",
        "otra vez": "again",
        "gerente": "manager",
        "persona": "human",
        "inaceptable": "unacceptable",
        "cancelar": "cancel",
        "molesto": "annoying",
        "puede": "can you",
        "nuestro": "our",
        "mi": "my",
    },
}
PATTERN = {
    lang: re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b", re.I)
    for lang, words in LEXICON.items()
}


def normalize(message):
    lang = message.get("lang")
    if lang not in LEXICON:
        return message
    text = PATTERN[lang].sub(lambda m: LEXICON[lang][m.group().casefold()], message["text"])
    return dict(message, text=text)


@dataclass
class Dialogue:
    speaker: Speaker
    start: np.ndarray
    step: np.ndarray
    turn_weights: np.ndarray | None = None

    @classmethod
    def fit(cls, speaker, rows):
        start = np.ones(2)
        step = np.ones((2, 2))
        for row in rows:
            previous = None
            for i, msg in enumerate(row["context"].get("thread", ())):
                role = msg.get("role")
                if role not in ROLES:
                    previous = None
                    continue
                j = ROLES.index(role)
                if i == 0:
                    start[j] += 1
                elif previous is not None:
                    step[previous, j] += 1
                previous = j
        return cls(speaker, np.log(start / start.sum()), np.log(step / step.sum(1, keepdims=True)))

    def transition(self, previous, current):
        return self.step

    def resolve(self, messages):
        if not messages:
            return []
        if any("timestamp" in m for m in messages):
            times = [m.get("timestamp") for m in messages]
            if any(type(t) not in (int, float) or not math.isfinite(t) for t in times) or len(
                set(times)
            ) != len(times):
                return None
            messages = sorted(messages, key=lambda m: m["timestamp"])
        msgs = [normalize(m) for m in messages]
        if all(m.get("role") in ROLES for m in msgs):
            return msgs
        score = self.start.copy()
        back = []
        for i, msg in enumerate(msgs):
            if i:
                edges = score[:, None] + self.transition(msgs[i - 1], msg)
                back.append(edges.argmax(0))
                score = edges.max(0)
            role = msg.get("role")
            if role in ROLES:
                score[1 - ROLES.index(role)] = -np.inf
            else:
                p = self.speaker.confidence(indices(msg["text"]))
                score += np.log([1 - p, p])
                if self.turn_weights is not None:
                    score[1] += turn_features(msgs, i) @ self.turn_weights
        path = [int(score.argmax())]
        for prev in reversed(back):
            path.append(int(prev[path[-1]]))
        return [dict(m, role=ROLES[j]) for m, j in zip(msgs, reversed(path), strict=True)]

    def filter(self, row, ranker):
        c = row["context"]
        messages = c.get("thread")
        if not messages:
            return ranker.filter(row) if "thread" not in c else row
        resolved = self.resolve(messages)
        if resolved is None:
            return row
        last = next(
            (i for i in reversed(range(len(resolved))) if resolved[i]["role"] == "customer"), None
        )
        if last is None:
            return row
        kept = resolved[: last + 1]
        # Ordering and locale are transport metadata, not language model tokens.
        if any("timestamp" in m or "lang" in m for m in kept):
            kept = [{k: v for k, v in m.items() if k not in ("timestamp", "lang")} for m in kept]
        if len(kept) != len(messages) or any(
            a is not b for a, b in zip(kept, messages, strict=True)
        ):
            row = dict(row, context=dict(c, thread=kept))
        return ranker.filter(row)


def turn_features(msgs, i):
    """Language-independent surface cues for adjacent messages."""
    row = [1.0, i == 0, i == len(msgs) - 1]
    for j in (i - 1, i, i + 1):
        t = msgs[j]["text"] if 0 <= j < len(msgs) else ""
        row.extend(
            ("?" in t, "!" in t, any(c.isdigit() for c in t), min(len(t) / 120, 1), t.endswith("."))
        )
    return np.asarray(row, dtype=float)


def adjacent_dialogue(speaker, rows):
    """Augment same-role transitions with split utterances and fit a local logit."""
    examples = []
    for row in rows:
        msgs = row["context"].get("thread", ())
        if not msgs or any(m.get("role") not in ROLES for m in msgs):
            continue
        examples.append(msgs)
        for i, m in enumerate(msgs):
            words = m["text"].split()
            if len(words) < 4:
                continue
            cut = len(words) // 2
            a, b = (dict(m, text=" ".join(part)) for part in (words[:cut], words[cut:]))
            examples.append([*msgs[:i], a, b, *msgs[i + 1 :]])
    if not examples:
        raise ValueError("need labeled threads")
    model = Dialogue.fit(speaker, ({"context": {"thread": t}} for t in examples))
    x = np.stack([turn_features(t, i) for t in examples for i in range(len(t))])
    y = np.asarray([m["role"] == "customer" for t in examples for m in t])
    w = np.zeros(x.shape[1])
    for _ in range(12):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        h = x.T @ ((p * (1 - p))[:, None] * x) + 3 * np.eye(len(w))
        w += np.linalg.solve(h, x.T @ (y - p) - 3 * w)
    model.turn_weights = w
    return model
