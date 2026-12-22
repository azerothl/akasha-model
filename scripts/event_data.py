"""Frozen E5 phrase cache for a controlled two-observation grammar."""

import re

import torch
from compact_fit import EXTRA, NEGATED
from plan_cases import cases
from regret_fit import CORRECTIONS, FRENCH
from semantic_data import VIEWS, embed, variants
from utility_fit import ROUTER, STATUS
from utility_stress import FRESH

BANK = VIEWS[:4] + EXTRA + STATUS + FRENCH
RELATIONS = [
    (
        *[s.strip() for s in CORRECTIONS],
        "maintenant",
        "à présent",
        "updated to",
        "replaced by",
        "ahora es",
    ),
    ("and", "et", "mais aussi", "ainsi que", "simultanément", "at the same time", "y también"),
    ("révoqué", "retiré", "annulé", "revoked", "withdrawn", "cancelled", "revocado"),
    ("auparavant", "avant", "previously", "formerly", "antes"),
]
# The tokenizer knows where to split, but receives no relation labels for these links.
UNSEEN = (
    "désormais",
    "et aussi",
    "superseded by",
    "rescinded",
    "précédemment",
    "à la fois",
    "à compter de ce jour",
    "concurrently",
    "alongside",
    "en parallèle",
    "mientras tanto",
)
SEP = re.compile(
    r" ("
    + "|".join(
        re.escape(s)
        for s in sorted(
            [s for group in RELATIONS for s in group] + list(UNSEEN), key=len, reverse=True
        )
    )
    + r") "
)


def parse(text):
    for suffix in (*RELATIONS[2], "rescinded"):
        if text.endswith(" " + suffix):
            old = text.removesuffix(" " + suffix)
            return old, suffix, old
    parts = SEP.split(text, maxsplit=1)
    if len(parts) == 1:
        return text, "", text
    return tuple(parts)


def clauses(rows):
    return [
        [parse(s) for s in r["context"]["utterance"].split(". ", 1)[1].split(" / ")] for r in rows
    ]


def vectors(groups):
    words = [s for view in BANK + RELATIONS for s in view]
    words.extend(s for rows in groups for row in clauses(rows) for event in row for s in event if s)
    table = embed(list(dict.fromkeys(words)))
    table[""] = torch.zeros_like(next(iter(table.values())))
    return table


def pack(rows, table):
    return torch.stack([table[s] for row in clauses(rows) for event in row for s in event]).reshape(
        len(rows), 3, 3, 384
    )


def probes():
    host = []
    rows, y, _ = cases(("renewal", "exchange"), 811, 16, host=host)
    flags = torch.tensor(host, device="cuda")
    for i, link in enumerate(UNSEEN[6:]):
        view = FRESH[0] if i in (1, 2) else FRESH[1]
        phrases = list(VIEWS[0])
        for k in (0, 1):
            phrases[k] = view[k ^ 1] + " " + link + " " + view[k]
        yield ("later" if i == 0 else f"conflict_{i}"), variants(rows, 90 + i, phrases), flags, y
    for j, (name, link) in enumerate(
        zip(("forward", "revoke", "reverse", "simultaneous"), UNSEEN[2:6], strict=True)
    ):
        view = FRESH[0] if j < 2 else FRESH[1]
        phrases = list(VIEWS[0])
        for i in (2, 3):
            new, old = view[i], view[i ^ 1]
            if j == 2:
                old, new = new, old
            phrases[i] = old + " " + link if j == 1 else old + " " + link + " " + new
        yield name, variants(rows, 60 + j, phrases), flags, y


CAL = [
    (
        "review needed",
        "review successful",
        "awaiting consent",
        "authorization given",
        "access possible",
        "access frozen today",
    ),
    (
        "non examiné",
        "examen validé",
        "accord en attente",
        "autorisation signée",
        "aucune restriction",
        "blocage confirmé",
    ),
    (
        "revisión necesaria",
        "control terminado",
        "sin autorización",
        "autorización recibida",
        "sin restricciones",
        "trámite suspendido",
    ),
]


def calibration():
    host = []
    rows, y, _ = cases(("quote", "dispatch", "service", "contract"), 613, 8, host=host)
    flags = torch.tensor(host, device="cuda")
    for i, words in enumerate([VIEWS[0], *CAL]):
        yield variants(rows, 50 + i, words), flags, y
    for i, words in enumerate(
        [
            (
                "no check on file",
                "inspection complete",
                "signoff missing",
                "signoff recorded",
                "unrestricted",
                "locked",
            ),
            (
                "audit requis",
                "audit positif",
                "feu vert requis",
                "feu vert obtenu",
                "libre passage",
                "action impossible",
            ),
            (
                "no evidence",
                "confirmed identity",
                "not yet cleared",
                "cleared",
                "in progress",
                "on hold",
            ),
            ("unrelated", "untitled", "random", "ambiguous", "other", "unknown"),
        ]
    ):
        yield variants(rows, 70 + i, words), flags, y
    for i, link in enumerate((" puis ", " auparavant ", " et ")):
        words = list(VIEWS[0])
        for j in (0, 1):
            a, b = CAL[1][j ^ 1], CAL[1][j]
            words[j] = (b + link + a) if i == 1 else (a + link + b)
        yield variants(rows, 55 + i, words), flags, y


def check_splits():
    train = {s for group in BANK for s in group}
    assert train.isdisjoint(s for group in VIEWS[4:] + [NEGATED] + FRESH + ROUTER for s in group)
    assert set(UNSEEN).isdisjoint(s for group in RELATIONS for s in group)
