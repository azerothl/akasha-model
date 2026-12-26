"""Learn which observation to retain using multilingual, order-swapped clause frames."""

import sys

import torch
from adaptive_official import SEEDS, components
from branch_memory import NEGATIVE, SemanticResolver, glossary
from event_data import check_splits, probes
from history_fit import memory
from history_latency import transfer
from regret_bench import views
from relay_memory import FRESH, LESSONS, methods, report
from repair_fit import restore
from scaleup_fit import trained
from semantic_data import embed
from torch.nn import functional as F

from akasha_model.repair import Directional

# Follow-up after inspecting the previous probes. Translations are intentional.
LESSONS_V2 = (
    (
        "replaced with",
        "supplanted with",
        "a cédé la place à",
        "remplacée par",
        "se sustituyó por",
        "reemplazado por",
    ),
    (
        "in parallel",
        "co-occurs with",
        "en concomitance",
        "en simultanéité",
        "en paralelo",
        "a un mismo tiempo",
    ),
    (
        "withdrawal effective",
        "annulled",
        "annulation effective",
        "révocation actée",
        "ya fue anulado",
        "se revocó",
    ),
    (
        "in previous records",
        "until recently",
        "jusque-là",
        "antérieurement",
        "en el registro anterior",
        "tiempo atrás",
    ),
)
RESERVE = (
    (
        "new status set to",
        "overwritten with",
        "a changé pour",
        "désormais fixé à",
        "ahora consta como",
        "se modificó a",
    ),
    (
        "also in effect",
        "at the very same time",
        "également en vigueur",
        "dans le même temps",
        "vigente también",
        "de manera concurrente",
    ),
    (
        "approval rescinded",
        "rendered void",
        "validation retirée",
        "a perdu tout effet",
        "se dejó sin efecto",
        "autorización retirada",
    ),
    (
        "prior listing",
        "as it was before",
        "version plus ancienne",
        "c'était alors",
        "según el registro previo",
        "tal como era antes",
    ),
)


NOVEL = (
    (
        "has now become",
        "revised as",
        "the entry now says",
        "a été remplacé par",
        "vaut à présent",
        "la nouvelle mention est",
        "se cambió por",
        "desde ahora es",
        "se ha convertido en",
    ),
    (
        "side by side with",
        "co-occurring with",
        "concurrent with",
        "en concomitance avec",
        "en même temps que",
        "de façon conjointe avec",
        "a un tiempo con",
        "de forma conjunta con",
        "a la par de",
    ),
    (
        "authorization cancelled",
        "no longer in force",
        "marked void",
        "accord résilié",
        "ne vaut plus",
        "validité retirée",
        "permiso retirado",
        "ha quedado sin efecto",
        "dado de baja",
    ),
    (
        "at an earlier stage",
        "recorded earlier as",
        "the old value was",
        "à une date antérieure",
        "l'ancienne valeur était",
        "au départ",
        "con anterioridad",
        "la antigua versión decía",
        "en una etapa previa",
    ),
)
FRAMES = (
    ("request pending", "request approved"),
    ("demande en attente", "demande acceptée"),
    ("solicitud pendiente", "solicitud aceptada"),
)


def encode(words):
    frames = [(a, b) for pair in FRAMES for a, b in (pair, pair[::-1])]
    queries = {s: [s, *(f"{a}, {s} {b}" for a, b in frames)] for s in words}
    bank = embed([q for group in queries.values() for q in group])
    return {s: torch.stack([bank[q] for q in group]) for s, group in queries.items()}


def learn(seed, train, table):
    torch.manual_seed(seed)
    x = torch.stack([table[s] for s in (*train, *NEGATIVE)])
    y = torch.tensor([*train.values(), *[4] * len(NEGATIVE)], device="cuda")
    center = x.mean(0)
    x = F.normalize(x - center, dim=-1)
    model = Directional().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.05, fused=True)
    for _ in range(160):
        loss = model.loss(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    return model.eval().requires_grad_(False), center


class Vote:
    def __init__(self, net, center, quorum):
        self.net, self.center, self.quorum = net, center, quorum

    def classify(self, x):
        return self.net.classify(F.normalize(x - self.center, dim=-1), self.quorum)


@torch.no_grad()
def plans(seed, groups, resolvers, model_factory=None):
    _, m, _, _, tasks = components(seed)
    mem = memory(seed, tasks)
    encoders = {}
    policies = {}
    if model_factory is None:
        models = [("scale", trained(seed, "scale"))]
        for origin in ("soft", "verified"):
            models.append((origin, restore(seed, origin, sorted(tasks))[0].net.encoder))
    else:
        models = model_factory(seed, tasks)
        resolvers = {"combined": resolvers["combined"]}
    for origin, net in models:
        for tag, resolver in resolvers.items():
            key = f"{origin}_{tag}-{seed}"
            encoders[key] = net
            policies[key] = resolver
    transfer(groups, m, mem, encoders, None, resolvers=policies)


class Agreement:
    def __init__(self, vote, ridge):
        self.vote, self.ridge = vote, ridge

    def classify(self, x):
        pred = self.vote.classify(x)
        other = self.ridge.classify(x[:, 0])
        return pred.masked_fill(pred != other, -1)


def main(extended=False, model_factory=None):
    check_splits()
    train, tests = glossary()
    train.update({s: i for i, group in enumerate(LESSONS) for s in group})
    if extended:
        train.update({s: i for i, group in enumerate(LESSONS_V2) for s in group})
    for name, groups in (("extra", FRESH), ("novel", NOVEL), ("reserve", RESERVE)):
        words = {s: i for i, group in enumerate(groups) for s in group}
        assert set(words).isdisjoint(s for group in tests.values() for s in group)
        tests[name] = words
    assert all(set(words).isdisjoint([*train, *NEGATIVE]) for words in tests.values())
    table = encode([*train, *NEGATIVE])
    table.update(encode([s for group in tests.values() for s in group]))
    isolated = {s: views[0] for s, views in table.items()}
    groups = [*views(), *probes()]
    for seed in SEEDS:
        baseline = methods(seed, train, tests, isolated)
        resolvers = {name: baseline[name] for name in ("ridge", "nearest", "supported")}
        model, center = learn(seed, train, table)
        for tag, quorum in (("direction", 1), ("quorum", 6)):
            resolver = SemanticResolver(Vote(model, center, quorum), table, train, embedder=encode)
            report(seed, tag, resolver, tests)
            resolvers[tag] = resolver
        conservative = Agreement(Vote(model, center, 6), baseline["ridge"].index)
        combined = SemanticResolver(conservative, table, train, embedder=encode)
        report(seed, "combined", combined, tests)
        resolvers["combined"] = combined
        plans(seed, groups, resolvers, model_factory)


if __name__ == "__main__":
    main("--extended" in sys.argv[1:])
