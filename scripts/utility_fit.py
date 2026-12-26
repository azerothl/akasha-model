"""Expand the semantic student, then learn counterfactual budget values."""

import argparse
import itertools
from pathlib import Path

import torch
from adaptive_official import components
from compact_fit import EXTRA, NEGATED, encode
from episode_data import SEEDS, load
from ncm_sample import stories
from semantic_data import VIEWS, datasets, embed, variants
from semantic_fit import batches, cache, flags
from torch.nn import functional as F

from akasha_model.case_world import PLANS, returns
from akasha_model.compact_world import SplitWorld, grams
from akasha_model.utility_world import BUDGETS, UtilityWorld, gains

OUT = Path("runs/utility")
# Each column pairs antonyms. Keep the final three sets for router fitting only.
STATUS = [
    (
        "not checked",
        "checked",
        "permission pending",
        "permission granted",
        "not frozen",
        "access frozen",
    ),
    (
        "not validated",
        "review complete",
        "consent not received",
        "consent confirmed",
        "processing allowed",
        "processing blocked",
    ),
    (
        "verification not done",
        "verification finished",
        "no approval yet",
        "approval obtained",
        "access allowed",
        "access denied",
    ),
    (
        "non contrôlé",
        "contrôlé",
        "accord manquant",
        "accord obtenu",
        "accès autorisé",
        "accès refusé",
    ),
    (
        "vérification incomplète",
        "vérification terminée",
        "autorisation en attente",
        "autorisation reçue",
        "traitement autorisé",
        "traitement suspendu",
    ),
    (
        "pas encore vérifié",
        "déjà vérifié",
        "consentement absent",
        "consentement reçu",
        "non bloqué",
        "service bloqué",
    ),
    (
        "no verificado",
        "ya verificado",
        "no aprobado",
        "ya aprobado",
        "no bloqueado",
        "acceso bloqueado",
    ),
    (
        "sin validar",
        "validado",
        "permiso pendiente",
        "permiso concedido",
        "paso abierto",
        "paso prohibido",
    ),
    (
        "sin revisar",
        "revisado",
        "falta permiso",
        "con permiso",
        "acceso libre",
        "acceso restringido",
    ),
]
ROUTER = [
    ("needs inspection", "passed inspection", "waiting", "granted", "free", "denied"),
    ("à examiner", "contrôle validé", "accord requis", "autorisé", "libre", "suspendu"),
    ("sin control", "confirmado", "en espera", "autorizado", "activo", "prohibido"),
]
LANG = [
    (
        (
            "",
            "case",
            "record",
            "file",
            "order",
            "ticket",
            "request",
            "account",
            "payment",
            "booking",
            "access",
            "entry",
        ),
        (
            "",
            "today",
            "at present",
            "for now",
            "as of today",
            "currently",
            "this morning",
            "at this time",
            "this week",
            "now",
        ),
    ),
    (
        (
            "",
            "cas",
            "document",
            "fiche",
            "commande",
            "ticket",
            "requête",
            "compte",
            "paiement",
            "réservation",
            "accès",
            "opération",
        ),
        (
            "",
            "ce jour",
            "à présent",
            "pour le moment",
            "actuellement",
            "ce matin",
            "à cette heure",
            "cette semaine",
            "aujourd’hui",
            "en ce moment",
        ),
    ),
    (
        (
            "",
            "caso",
            "registro",
            "archivo",
            "orden",
            "ticket",
            "solicitud",
            "cuenta",
            "pago",
            "reserva",
            "acceso",
            "entrada",
        ),
        (
            "",
            "hoy",
            "de momento",
            "por ahora",
            "actualmente",
            "esta mañana",
            "a esta hora",
            "esta semana",
            "ahora",
            "por el momento",
        ),
    ),
]


def corpus():
    base = VIEWS[:4] + EXTRA
    phrases = [s for view in base for s in view]
    for i, view in enumerate(STATUS):
        for prefix, suffix in itertools.product(*LANG[i // 3]):
            phrases.extend(" ".join(filter(None, (prefix, w, suffix))) for w in view)
    held = {s for view in VIEWS[4:] + [NEGATED] + ROUTER for s in view}
    assert held.isdisjoint(phrases)
    # Unique multiword concepts from the training shard only.
    spans = list(
        dict.fromkeys(" ".join(prompt.split()[-5:]) for prompt, _ in stories("train", 5000))
    )
    spans = [s for s in spans if len(s.split()) >= 3 and len(s.encode()) <= 64 and s not in held][
        :4096
    ]
    assert len(spans) == 4096
    conflicts = [
        a + " " + join + " " + b
        for view in STATUS
        for a, b in zip(view[::2], view[1::2], strict=True)
        for join in ("but", "mais", "pero")
    ]
    return phrases, spans, conflicts


def examples():
    phrases, spans, conflicts = corpus()
    texts = phrases + spans + conflicts
    vectors = embed(texts)
    print("counts", len(phrases), len(spans), len(conflicts), flush=True)
    return (
        torch.tensor([grams(s) for s in texts], device="cuda"),
        torch.stack([vectors[s] for s in texts]),
        len(phrases),
        len(conflicts),
    )


def distill(net, data, preserve):
    ids, teacher, n, nc = data
    anchor = teacher[:48].reshape(-1, 6, 384)
    centers = F.normalize(anchor.mean(0), dim=-1)
    with torch.no_grad():
        reference = net(ids[:48])
        prototype = F.normalize(reference.reshape(-1, 6, 384).mean(0), dim=-1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, fused=True)
    for _ in range(480):
        j = torch.randint(n, (128,), device="cuda")
        i = torch.cat(
            (
                j,
                torch.randint(n, len(ids) - nc, (96,), device="cuda"),
                torch.randint(len(ids) - nc, len(ids), (32,), device="cuda"),
            )
        )
        pred = net(ids[i])
        logits = pred @ centers.T / 0.04
        loss = (
            1 - (pred * teacher[i]).sum(1).mean() + 0.2 * F.cross_entropy(logits[: len(j)], j % 6)
        )
        # Contradictory statements must not be assigned a confident single label.
        loss = loss - 0.05 * logits[-32:].log_softmax(1).mean()
        if preserve:
            loss = loss + 2 * (1 - (net(ids[:48]) * reference).sum(1).mean())
            loss = loss + 0.5 * (1 - (pred[: len(j)] * prototype[j % 6]).sum(1).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def training_cases(model, m):
    rows, y, _, _ = datasets()
    plans = torch.tensor(PLANS, device="cuda")
    states = flags(rows)
    latent = []
    ranks = []
    targets = []
    for j, words in enumerate(ROUTER + VIEWS[:1]):
        group = variants(rows, 10 + j, words)
        context = cache(m, batches(group))[2]
        ids = encode(group)
        for rate in (0.0, 0.35):
            noisy = ids.masked_fill(torch.rand(ids.shape, device="cuda") < rate, 0)
            h = model.state(noisy, context)
            rank, _ = SplitWorld.route(model, h, states, plans)
            choices = torch.stack(
                [rank.argmax(1)] + [model.simulate(h, rank, plans, k) for k in BUDGETS[1:]], 1
            )
            latent.append(h)
            ranks.append(rank)
            targets.append(gains(returns(y), choices))
    return torch.cat(latent), torch.cat(ranks), torch.cat(targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preserve", action="store_true")
    args = parser.parse_args()
    tag = "preserve" if args.preserve else "utility"
    OUT.mkdir(exist_ok=True, parents=True)
    data = examples()
    for seed in SEEDS:
        _, m, _, _, tasks = components(seed)
        torch.manual_seed(seed)
        net = UtilityWorld(tasks).cuda()
        initial = load(Path("runs/compact") / f"split-{seed}.pt")
        assert set(initial) == set(SplitWorld(tasks).state_dict())
        net.load_state_dict(initial, strict=False)
        distill(net.encoder, data, args.preserve)
        net.eval()
        h, rank, target = training_cases(net, m)
        opt = torch.optim.AdamW(net.value.parameters(), lr=0.003, fused=True)
        for _ in range(320):
            i = torch.randint(len(h), (192,), device="cuda")
            loss = F.mse_loss(net.estimate(h[i], rank[i]), target[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(
            seed, len(h), int((target > 0).any(1).sum()), int((target < 0).any(1).sum()), flush=True
        )
        torch.save(net.state_dict(), OUT / f"{tag}-{seed}.pt")


if __name__ == "__main__":
    main()
