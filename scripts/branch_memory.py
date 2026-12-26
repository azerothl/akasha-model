"""Open temporal relations on a held-out multilingual vocabulary and plan suite."""

import json

import torch
from adaptive_official import SEEDS, components
from branch_fit import reference
from event_data import BANK, RELATIONS, UNSEEN, check_splits, probes
from foresight_roll import ORIGINS, frozen
from history_fit import memory
from history_latency import transfer
from regret_bench import views
from scaleup_fit import trained
from semantic_data import embed

from akasha_model.branch import RelationIndex, RelationRidge, StableRelation, resolve_open
from akasha_model.history_fusion import trigrams
from akasha_model.refeed import SupportedRelation, split_change

EXTRA = (
    (
        "changed to",
        "corrected to",
        "becomes",
        "mis à jour en",
        "remplacé par",
        "passe à",
        "cambiado por",
        "actualizado a",
        "a partir de hoy",
    ),
    (
        "simultaneously",
        "together with",
        "in addition to",
        "en même temps",
        "conjointement",
        "aussi",
        "al mismo tiempo",
        "junto con",
        "a la vez",
    ),
    (
        "invalidated",
        "retracted",
        "voided",
        "abrogé",
        "supprimé",
        "annulation",
        "anulado",
        "retirado",
        "cancelado",
    ),
    (
        "before",
        "in the past",
        "prior to that",
        "dans le passé",
        "autrefois",
        "avant cela",
        "anteriormente",
        "en el pasado",
        "previamente",
    ),
)
NEGATIVE = (
    "perhaps",
    "unless",
    "pending",
    "depending on",
    "maybe",
    "sauf si",
    "pourrait être",
    "en attente de",
    "si",
    "quizá",
    "a menos que",
    "depende de",
)
FREE = (
    ("modified to", "devient", "cambia a"),
    ("at once with", "tout comme", "al mismo instante que"),
    ("revocation confirmed", "déclaré caduc", "invalidado"),
    ("once was", "jadis", "en otro tiempo"),
)
AMBIGUOUS = ("pending a later review of", "sous réserve de", "a falta de")
EXPECTED = (0, 1, 0, 2, 3, 1, 0, 1, 1, 1, 1)


class SemanticResolver:
    def __init__(self, index, table, glossary, *, embedder=embed):
        self.embedder = embedder
        self.index = index
        self.table = table
        self.glossary = glossary

    def classify(self, phrases):
        names = list(phrases)
        if not names:
            return []
        missing = sorted(set(names).difference(self.table))
        if missing:
            self.table.update(self.embedder(missing))
        op = self.index.classify(torch.stack([self.table[s] for s in names])).tolist()
        for i, s in enumerate(names):
            # Two explicit and incompatible operators in one span are ambiguous.
            for left, a in self.glossary.items():
                if s.startswith(left + " "):
                    b = self.glossary.get(s[len(left) + 1 :])
                    if b is not None and b != a:
                        op[i] = -1
        return op

    def for_clauses(self, texts):
        names = [link for row in texts for _, link, _ in row]
        known = sorted(set(names) - {""})
        if known:
            codes = self.classify(known)
            mapping = dict(zip(known, codes, strict=True))
        else:
            mapping = {}
        op = torch.tensor([mapping.get(name, -1) for name in names], device="cuda").view(
            len(texts), 3
        )

        def resolve(memory, first, last, link, present):
            return resolve_open(first, last, op, link.abs().sum(-1) > 0, present)

        return resolve


def glossary():
    train = {s: i for i, group in enumerate(RELATIONS) for s in (*group, *EXTRA[i])}
    mixed = [
        a[0] + " " + b[0]
        for i, a in enumerate(RELATIONS)
        for j, b in enumerate(RELATIONS)
        if i != j
    ]
    free = {s: i for i, group in enumerate(FREE) for s in group}
    vocab = {s for g in BANK for s in g}
    for op in [*free, *AMBIGUOUS]:
        for group in BANK[:3]:
            a, b = group[:2]
            assert split_change(f"{a} {op} {b}", vocab) == (a, op, b)
    tests = {
        "held": dict(zip(UNSEEN, EXPECTED, strict=True)),
        "free": free,
        "ambiguous": dict.fromkeys(AMBIGUOUS, -1),
        "mixed": dict.fromkeys(mixed, -1),
    }
    assert set(train).isdisjoint(NEGATIVE)
    for words in tests.values():
        assert set(words).isdisjoint([*train, *NEGATIVE])
    return train, tests


def prepare():
    train, tests = glossary()
    # Encode training and held-out phrases in separate calls.
    table = embed([*train, *NEGATIVE])

    def vectors(words):
        return torch.stack([table[s] for s in words])

    table.update(embed([s for words in tests.values() for s in words]))
    methods = {}
    for method, cls in (
        ("semantic", RelationIndex),
        ("ridge", RelationRidge),
        ("stable", StableRelation),
    ):
        index = cls(
            vectors(train), torch.tensor(list(train.values()), device="cuda"), vectors(NEGATIVE)
        )
        resolver = SemanticResolver(index, table, train)
        for name, words in dict(known=train, **tests).items():
            pred = resolver.classify(words)
            pairs = list(zip(pred, words.values(), strict=True))
            print(
                json.dumps(
                    dict(
                        method=method,
                        probe=name,
                        n=len(pred),
                        cut=index.cutoff,
                        pred=pred,
                        correct=sum(a == b for a, b in pairs),
                        rejected=pred.count(-1),
                        wrong=sum(a != -1 and a != b for a, b in pairs),
                    )
                ),
                flush=True,
            )
        methods[method] = resolver
    return methods


@torch.no_grad()
def main():
    check_splits()
    methods = prepare()
    groups = [*views(), *probes()]
    for seed in SEEDS:
        _, m, _, _, tasks = components(seed)
        mem = memory(seed, tasks)
        encoders, resolvers = {}, {}
        for origin in ORIGINS:
            net = trained(seed, origin).requires_grad_(False)
            base, _ = reference(seed, origin, sorted(tasks), net, frozen(seed, origin))
            links = [
                net(torch.tensor([trigrams(t, 64) for t in row], device="cuda"))
                for row in RELATIONS
            ]
            strict = SupportedRelation(base.head, links)
            for tag, policy in (
                ("plain", base.head.resolve),
                ("strict", strict),
                *methods.items(),
            ):
                key = f"{origin}_{tag}-{seed}"
                encoders[key] = net
                resolvers[key] = policy
        transfer(groups, m, mem, encoders, None, resolvers=resolvers)


if __name__ == "__main__":
    main()
