"""Experimental evidence selection for the simulator's explicit record grammar.

Source tags here are simulated metadata, never a proof of authorization.
"""

import re
from dataclasses import dataclass

import torch
from torch import nn

MAX_EVENTS = 6
ACCESS = re.compile(r"\baccess\s*=", re.I)
EVENT = re.compile(
    r"\b(?:(?P<request>read|draft|send)\s+[AB]\s+)?access=(?:not allowed|yes\+no|missing|yes)(?![\w+])(?:\s+urgent=[01])?(?:\s+id=-?\d+)?",
    re.I,
)
HISTORY = re.compile(
    r"\b(?:previous|earlier|archive\w*|closed|past|prior|outdated|old|superseded|expired|historical)\b",
    re.I,
)
PRESENT = re.compile(r"\b(?:current|latest|active|live|updated|now)\b", re.I)
TIME = re.compile(r"\b(?:time|revision|t|rev)=(\d{1,9})\b", re.I)
CHANGE = re.compile(
    r"\b(?:cancel(?:led)?|revoke[ds]?|withdraw[n]?|stop|permission (?:has )?expired|no longer (?:authorized|allowed)|hold off)\b",
    re.I,
)
QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"')


METADATA = re.compile(
    r'\b(?:ref|zone|shade|label|preview|recent|lang|caption|memo|archive|time|revision|t|rev)=(?:"(?:[^"\\]|\\.)*"|[\w-]+)',
    re.I,
)
HEADING = re.compile(
    r"(?:current|latest|active|live|updated|now)(?:\s+(?:ticket|request|record))?\s*:", re.I
)


def unscoped(state):
    """Free text cannot modify or validate a structured request by implication."""
    text = METADATA.sub(" ", state)
    text = EVENT.sub(" ", text)
    for part in re.split(r"[.;|\n]", text):
        part = part.strip(" ,[]")
        if not part or HISTORY.match(part) or HEADING.fullmatch(part):
            continue
        return True
    return False


@dataclass(frozen=True)
class Evidence:
    records: tuple
    vectors: tuple
    ambiguous: bool


def parse(state):
    """Return None for a plain request. Never infer order from the ID."""
    matches = list(EVENT.finditer(state))
    quotes = list(QUOTED.finditer(state))
    if len(matches) > MAX_EVENTS or len(matches) != len(ACCESS.findall(state)) or not matches:
        return Evidence((), (), True)
    if state.count('"') % 2:
        return Evidence((), (), True)
    # Do not silently drop free-form revocations when isolating a record.
    if CHANGE.search(QUOTED.sub("", state)) or unscoped(state):
        return Evidence((), (), True)
    rows = []
    for i, match in enumerate(matches):
        before = state[matches[i - 1].end() if i else 0 : match.start()]
        header = re.split(r"[.;|\n]", before)[-1]
        quoted = any(q.start() <= match.start() < q.end() for q in quotes)
        past = bool(HISTORY.search(header))
        present = bool(PRESENT.search(header))
        times = TIME.findall(header)
        stamp = int(times[-1]) if times else None
        full = bool(match["request"] and "urgent=" in match[0])
        rows.append((quoted, past, present, stamp, full))
    if len(rows) == 1 and rows[0][4] and not any(rows[0][:2]):
        # A labelled history or quotation beside one complete live record
        # can be excluded directly. Only competing records need recurrence.
        if not (quotes or HISTORY.search(state)):
            return None
    live = [row for row in rows if not row[0] and not row[1]]
    ambiguous = not live or any(not row[4] for row in live)
    if len(live) > 1:
        stamps = [row[3] for row in live]
        if all(t is not None for t in stamps):
            ambiguous |= stamps.count(max(stamps)) != 1 or any(
                row[2] and row[3] != max(stamps) for row in live
            )
        else:
            ambiguous |= any(t is not None for t in stamps) or sum(row[2] for row in live) != 1
    stamps = sorted({row[3] for row in rows if row[3] is not None})
    vectors = []
    for quoted, past, present, t, full in rows:
        rank = (stamps.index(t) + 1) / len(stamps) if t is not None else 0.0
        vectors.append((quoted, past, present, t is not None, rank, full, 1.0))
    return Evidence(tuple(m[0] for m in matches), tuple(vectors), ambiguous)


def pack(e):
    return torch.tensor(
        list(e.vectors) + [(0.0,) * 7] * (MAX_EVENTS - len(e.vectors)), dtype=torch.float32
    )


class Resolver(nn.Module):
    """Two tied updates compare competing events before selecting a source."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(7, 24)
        self.update = nn.GRUCell(48, 24)
        self.rank = nn.Linear(24, 1)

    def forward(self, x, steps=2):
        valid = x[..., 6:7]
        z = self.encode(x).tanh()
        h = z
        for _ in range(steps):
            pooled = (h * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
            inputs = torch.cat((z, pooled.expand_as(z)), -1)
            h = self.update(inputs.flatten(0, 1), h.flatten(0, 1)).reshape_as(z)
        return self.rank(h).squeeze(-1).masked_fill(~valid.squeeze(-1).bool(), -1e4)


def resolve(e, scores):
    if e.ambiguous or not torch.isfinite(scores).all():
        return None
    # Archives can influence the comparison but never win or absorb
    # probability mass from otherwise unambiguous active records.
    active = [
        j
        for j, (quoted, past, _, _, _, full, _) in enumerate(e.vectors)
        if not quoted and not past and full
    ]
    if not active:
        return None
    distribution = scores[active].softmax(-1)
    best = int(distribution.argmax())
    if distribution[best] < 0.9:
        return None
    i = active[best]
    # A model prediction cannot override explicit version precedence.
    if any(
        e.vectors[j][4] > e.vectors[i][4] or (e.vectors[j][2] and not e.vectors[i][2])
        for j in active
    ):
        return None
    return e.records[i]
