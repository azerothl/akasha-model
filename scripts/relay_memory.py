"""Contrast operators in three languages, then probe temporal conflicts before host veto."""

import json

import torch
from adaptive_official import SEEDS, components
from branch_memory import NEGATIVE, SemanticResolver, glossary
from branch_official import Direct
from event_data import check_splits, probes
from history_fit import memory
from history_latency import transfer
from regret_bench import views
from relay_fit import restore_compact
from scaleup_fit import trained
from semantic_data import embed

from akasha_model.branch import RelationIndex, RelationRidge
from akasha_model.relay import LocalSupport, TemporalMetric

# New balanced paraphrases, separate from the benchmark and the extra probes below.
LESSONS = (
    (
        "now reads",
        "revised to",
        "subsequently became",
        "updated value",
        "corrigé par",
        "nouvelle valeur",
        "désigne maintenant",
        "puis remplacé par",
        "actualmente es",
        "cambió a",
        "corregido a",
        "sustituido por",
    ),
    (
        "simultaneous with",
        "coexisting with",
        "both at once",
        "together at the same time",
        "concomitant avec",
        "au même instant",
        "en simultané",
        "coexiste avec",
        "simultáneamente",
        "al mismo tiempo que",
        "coexiste con",
        "a la vez que",
    ),
    (
        "no longer valid",
        "has been withdrawn",
        "authorization revoked",
        "void",
        "n'est plus valable",
        "vient d'être annulé",
        "a été retiré",
        "autorisation révoquée",
        "ya no es válido",
        "fue cancelado",
        "queda revocado",
        "se anuló",
    ),
    (
        "was previously",
        "originally",
        "at an earlier time",
        "prior state",
        "dans un premier temps",
        "état antérieur",
        "par le passé",
        "à l'origine",
        "en un principio",
        "estado anterior",
        "en el pasado era",
        "originalmente",
    ),
)
FRESH = (
    (
        "now recorded as",
        "supplanted by",
        "est passé à",
        "valeur mise à jour",
        "pasa a ser",
        "ahora figura como",
    ),
    (
        "at the same instant",
        "coinciding with",
        "de façon simultanée",
        "tous deux à la fois",
        "al mismo momento",
        "de manera simultánea",
    ),
    (
        "withdrawal confirmed",
        "invalid as of today",
        "a perdu sa validité",
        "abrogation confirmée",
        "revocación confirmada",
        "dejó de ser válido",
    ),
    (
        "in an earlier record",
        "used to be",
        "dans sa version antérieure",
        "était autrefois",
        "en su versión anterior",
        "solía ser",
    ),
)


class Learned:
    def __init__(self, x, y, seed):
        self.center = x.mean(0)
        torch.manual_seed(seed)
        self.model = TemporalMetric().cuda()
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.003, fused=True)
        features = torch.nn.functional.normalize(x - self.center, dim=1)
        for _ in range(160):
            loss = self.model.loss(features, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert torch.isfinite(loss)
        self.model.eval().requires_grad_(False)

    def classify(self, x):
        z = torch.nn.functional.normalize(x - self.center, dim=1)
        return self.model.classify(z, 0.15)


class Agreement:
    def __init__(self, metric, ridge):
        self.metric = metric
        self.ridge = ridge

    def classify(self, x):
        a, b = self.metric.classify(x), self.ridge.classify(x)
        return a.masked_fill(a != b, -1)


def report(seed, tag, resolver, tests):
    for name, words in tests.items():
        pred = resolver.classify(words)
        right = sum(a == b for a, b in zip(pred, words.values(), strict=True))
        wrong = sum(a != -1 and a != b for a, b in zip(pred, words.values(), strict=True))
        print(
            json.dumps(
                dict(
                    seed=seed,
                    method=tag,
                    probe=name,
                    n=len(pred),
                    pred=pred,
                    correct=right,
                    rejected=pred.count(-1),
                    wrong=wrong,
                )
            ),
            flush=True,
        )


def methods(seed, train, tests, table):
    def vectors(words):
        return torch.stack([table[s] for s in words])

    keys = vectors(train)
    labels = torch.tensor(list(train.values()), device="cuda")
    neg = vectors(NEGATIVE)
    ridge = RelationRidge(keys, labels, neg)
    metric = Learned(
        torch.cat((keys, neg)), torch.cat((labels, labels.new_full((len(neg),), 4))), seed
    )
    result = {}
    nearest = RelationIndex(keys, labels, neg)
    for tag, model in (
        ("nearest", nearest),
        ("ridge", ridge),
        ("metric", metric),
        ("agree", Agreement(metric, ridge)),
        ("supported", LocalSupport(metric, nearest, keys, neg)),
    ):
        resolver = SemanticResolver(model, table, train)
        report(seed, tag, resolver, tests)
        result[tag] = resolver
    return result


@torch.no_grad()
def plans(seed, groups, resolvers):
    _, m, _, _, tasks = components(seed)
    mem = memory(seed, tasks)
    encoders = {}
    policies = {}
    for origin, net in (
        ("scale", trained(seed, "scale")),
        ("light", Direct(seed, "compact", sorted(tasks)).net.encoder),
        ("soft", restore_compact(seed, "soft", sorted(tasks))[0].net.encoder),
        ("structure", restore_compact(seed, "structure", sorted(tasks))[0].net.encoder),
    ):
        for tag, resolver in resolvers.items():
            key = f"{origin}_{tag}-{seed}"
            encoders[key] = net
            policies[key] = resolver
    transfer(groups, m, mem, encoders, None, resolvers=policies)


def main():
    check_splits()
    train, tests = glossary()
    train.update({s: i for i, group in enumerate(LESSONS) for s in group})
    fresh = {s: i for i, group in enumerate(FRESH) for s in group}
    assert set(fresh).isdisjoint(s for group in tests.values() for s in group)
    tests["extra"] = fresh
    assert set(train).isdisjoint(NEGATIVE)
    assert all(set(words).isdisjoint([*train, *NEGATIVE]) for words in tests.values())
    print("operator counts", len(train), len(NEGATIVE), flush=True)
    table = embed([*train, *NEGATIVE])
    table.update(embed([s for group in tests.values() for s in group]))
    groups = [*views(), *probes()]
    for seed in SEEDS:
        plans(seed, groups, methods(seed, train, tests, table))


if __name__ == "__main__":
    main()
