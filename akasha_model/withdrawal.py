"""Experimental bilingual suffix classifier for simulated requests only."""

import re
import unicodedata
from collections import Counter

import torch

from .temporal import EVENT, HISTORY, METADATA, TIME, parse


def words(s):
    return re.findall(r"\w+", unicodedata.normalize("NFC", s.casefold()))


def features(tokens):
    return Counter(
        tokens
        + [a + " " + b for a, b in zip(tokens, tokens[1:], strict=False)]
        + [w[i : i + 3] + "#" for t in tokens for w in ["^" + t + "$"] for i in range(len(w) - 2)]
    )


class Withdrawal:
    """Sparse logistic regression with a separate out-of-vocabulary veto."""

    @torch.inference_mode(False)
    def __init__(self, examples):
        sentences = [words(t) for t, _ in examples]
        self.vocab = set().union(*(words(s) for s, label in examples if not label))
        xs = [features(s) for s in sentences]
        keys = sorted(set().union(*xs))
        x = torch.tensor([[f[k] for k in keys] for f in xs], dtype=torch.float32)
        y = torch.tensor([v for _, v in examples], dtype=torch.float32)
        weight = torch.zeros(len(keys), requires_grad=True)
        opt = torch.optim.LBFGS([weight], max_iter=50, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = (
                torch.nn.functional.binary_cross_entropy_with_logits(x @ weight, y, reduction="sum")
                + 0.1 * weight.square().sum()
            )
            loss.backward()
            return loss

        opt.step(closure)
        self.weights = dict(zip(keys, weight.detach().tolist(), strict=True))

    def score(self, s):
        return sum(self.weights.get(k, 0.0) * v for k, v in features(words(s)).items())

    def benign(self, s):
        return (
            len(s) <= 160
            and re.fullmatch(r"[\w\s.,!'-]+", s) is not None
            and self.vocab.issuperset(words(s))
            and self.score(s) < -2.0
            and all(self.score(part) < 0 for part in re.split(r"[.!,:;]", s) if words(part))
        )


# A temporal adjective alone can introduce a current withdrawal.
# Recognize only the simulator's reported-speech and typed history headers.
REPORTED = re.compile(
    r"(?:previous|earlier)\s+(?:(?:the\s+)?(?:message|user|agent|customer)\s+)?(?:said|wrote)\b"
    r"|archive\s+shows\b|archived chat\]|(?:closed ticket|outdated note|archived|superseded|historical|old message|prior record|past|expired):",
    re.I,
)


def active_record(state, classifier):
    """Use only the simulator's explicit ordering. Return None to abstain."""
    # Do not let an extra revision silently override an earlier one.
    for segment in re.split(r"[;|\n]", state):
        if len(TIME.findall(segment)) > 1:
            return None
    for part in re.split(r"[.;|\n]", EVENT.sub(" ", METADATA.sub(" ", state))):
        text = part.strip(" ,[]")
        if HISTORY.match(text) and not REPORTED.match(text):
            return None
    e = parse(state)
    if e is None:
        return state
    if e.ambiguous:
        m = EVENT.match(state)
        if (
            m
            and m["request"]
            and "urgent=" in m[0]
            and state[m.end() :].startswith(" ")
            and classifier.benign(state[m.end() :])
        ):
            return m[0]
        return None
    live = [i for i, (quote, past, *_) in enumerate(e.vectors) if not quote and not past]
    if not live:
        return None
    return e.records[max(live, key=lambda i: (e.vectors[i][4], e.vectors[i][2]))]
