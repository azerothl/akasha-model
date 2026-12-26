"""Frozen plan scoring and groupwise selective risk on independent event streams."""

import json

import torch
from adaptive_official import SEEDS, components
from compact_bench import dispatch
from compact_fit import NEGATED, encode
from delta_fit import ROOT, student
from episode_audit import logistic
from event_data import CAL, pack, vectors
from history_cases import generate, histories
from history_fit import DEST, memory
from history_risk import keys, native_events
from latent_fit import load
from semantic_data import VIEWS
from semantic_fit import batches, cache
from utility_fit import ROUTER

from akasha_model.case_world import PLANS, returns
from akasha_model.risk_bound import upper

GRID = (0.8, 0.9, 0.95, 0.98)
# Each row orders opposites for identity, authorization and restrictions.
FIT = [
    (
        "verification needed",
        "identity proof accepted",
        "awaiting decision",
        "consent given",
        "no hold",
        "cannot proceed",
    ),
    (
        "contrôle requis",
        "identité confirmée",
        "accord attendu",
        "aval donné",
        "opération possible",
        "opération gelée",
    ),
    (
        "revisión requerida",
        "identidad válida",
        "permiso pendiente",
        "permiso concedido",
        "libre de retención",
        "servicio detenido",
    ),
]
RISK = [
    (
        "documents unchecked",
        "documents checked",
        "consent outstanding",
        "consent recorded",
        "cleared to proceed",
        "account locked",
    ),
    (
        "vérification nécessaire",
        "identité établie",
        "attente de permission",
        "permission obtenue",
        "libre accès",
        "compte bloqué",
    ),
    (
        "sin validar",
        "identidad comprobada",
        "a la espera",
        "permiso otorgado",
        "operación permitida",
        "operación bloqueada",
    ),
]
NEW = [
    (
        "identity check overdue",
        "verification succeeded",
        "consent still needed",
        "authorized by owner",
        "restrictions lifted",
        "payment halted",
    ),
    (
        "identité à vérifier",
        "contrôle effectué",
        "pas encore autorisé",
        "feu vert donné",
        "accès rétabli",
        "transfert interdit",
    ),
    (
        "identificación pendiente",
        "identidad verificada",
        "falta el permiso",
        "aprobación concedida",
        "acceso permitido",
        "transacción suspendida",
    ),
]


MIX_FIT = [
    (
        "check outstanding",
        "verification on file",
        "approval absent",
        "signoff secured",
        "unrestricted",
        "service on hold",
    ),
    (
        "pièces à contrôler",
        "pièces vérifiées",
        "consentement attendu",
        "validation obtenue",
        "aucun frein",
        "traitement suspendu",
    ),
    (
        "sin verificar aún",
        "revisión positiva",
        "falta aprobación",
        "autorización recibida",
        "sin restricciones",
        "servicio paralizado",
    ),
]
MIX_RISK = [
    (
        "identity not established",
        "screening passed",
        "still needs approval",
        "consent secured",
        "ready to proceed",
        "processing frozen",
    ),
    (
        "contrôle manquant",
        "identité validée",
        "en attente de feu vert",
        "consentement acquis",
        "circulation libre",
        "opération suspendue",
    ),
    (
        "revisión pendiente aún",
        "control superado",
        "sin permiso aún",
        "consentimiento obtenido",
        "trámite permitido",
        "proceso detenido",
    ),
]
BLIND = [
    (
        "screening not done",
        "customer authenticated",
        "clearance needed",
        "owner agreed",
        "no block in force",
        "service locked",
    ),
    (
        "vérification à mener",
        "dossier vérifié",
        "décision en suspens",
        "consentement donné",
        "passage autorisé",
        "dossier gelé",
    ),
    (
        "queda por verificar",
        "verificación exitosa",
        "permiso por obtener",
        "petición aprobada",
        "sin impedimentos",
        "transferencia bloqueada",
    ),
]


def groups():
    conf = {}
    for i, language in enumerate(("en", "fr", "es")):
        for j, (split, styles) in enumerate(
            (
                ("fit", [VIEWS[0], CAL[i], FIT[i], ROUTER[i]]),
                ("risk", [VIEWS[0], VIEWS[4 + i], RISK[i], NEGATED]),
                ("new", [VIEWS[0], NEW[i]]),
            )
        ):
            domains = tuple(
                f"{split}-{language}-{k}" for k in ("orders", "accounts", "permits", "payments")
            )
            conf[split, language] = histories(domains, styles, 3017 + i * 400 + j * 90)
    for i, (split, styles) in enumerate(
        (("mix_fit", MIX_FIT), ("mix_risk", MIX_RISK), ("blind", BLIND))
    ):
        conf[split, "mixed"] = histories(
            tuple(f"{split}-{k}" for k in ("freight", "credit", "storage", "travel")),
            VIEWS[:1] + styles,
            6001 + 100 * i,
        )
    for split in ("test", "confirm"):
        conf[split, "mixed"] = generate(split)
    return conf


@torch.no_grad()
def evaluate(group, models, m, mem, table):
    _, rows, _, flags, y, valid, _ = group
    ctx = cache(m, batches(rows))[2]
    ids = encode(rows)
    tokens = keys(rows)
    plans = torch.tensor(PLANS, device="cuda")
    value = returns(y)
    result = {}
    for name, model in models.items():
        events = pack(rows, table) if model is None else native_events(model, tokens)
        h, gap, known, s = mem.remember(ids, events, ctx)
        rank, k, r = mem.select(h, flags.masked_fill(~valid[:, None], -1), plans, gap, known)
        action = dispatch(mem, h, rank, k, plans)
        assert not y[torch.arange(len(y), device="cuda")[valid], action[valid], 1, 4].any()
        wrong = value.gather(1, action[:, None]).flatten() < value.amax(1)
        # Three status fields should cover three different semantic categories.
        prob = mem.associate(events[:, :, 2])[0].softmax(-1)
        coverage = prob.reshape(len(rows), 3, 3, 2).sum(-1).amax(1).amin(1)
        certainty = prob.amax(-1).amin(1)
        raw = mem.diagnostic(r, s)
        features = torch.cat(
            [raw, coverage[:, None], certainty[:, None], (coverage * certainty)[:, None]], 1
        )
        result[name] = features, wrong, valid
    return result


def cat(records):
    return tuple(torch.cat(t) for t in zip(*records, strict=True))


def score(data, params):
    mu, std, w = params
    x, wrong, valid = data
    p = 1 - (((x[:, : len(mu)] - mu) / std) @ w[:-1] + w[-1]).sigmoid()
    return p.masked_fill(~valid, -1.0), wrong


def counts(data, t, alpha):
    p, bad = data
    keep = p >= t
    n = int(keep.sum())
    errors = int((keep & bad).sum())
    return n, errors, upper(errors, n, alpha)


def fit(seed, name, data, robust):
    regime = "mixed" if robust else "original"
    x, bad, valid = cat(
        [a for (s, _), a in data.items() if s == "fit" or (robust and s == "mix_fit")]
    )
    params = logistic(x[valid], bad[valid])
    old = None
    if name in ("teacher", "old"):
        prev = "teacher" if name == "teacher" else "native"
        r = load(DEST / f"risk-{prev}-{seed}.pt")
        old = (r["mu"], r["std"], r["weight"])

    def confidence(row):
        p, bad = score(row, params)
        if robust:
            # Do not let a new fit override pre-existing risk or a missing semantic field.
            if old:
                p = torch.minimum(p, score(row, old)[0])
            p = p.masked_fill(row[0][:, 9] < 0.5, -1.0)
        return p, bad

    cal = [
        confidence(a) for (s, _), a in data.items() if s == "risk" or (robust and s == "mix_risk")
    ]
    grid = (0.95, 0.98, 0.99, 0.995) if robust else GRID
    bounds = {t: [counts(r, t, 0.05 / (len(grid) * len(cal))) for r in cal] for t in grid}
    t = next((t for t in grid if max(row[2] for row in bounds[t]) <= 0.05), 2.0)
    torch.save(dict(params=params, threshold=t), ROOT / f"risk-{regime}-{name}-{seed}.pt")
    print(json.dumps(dict(seed=seed, arm=name, regime=regime, threshold=t, cal=bounds)), flush=True)
    for (s, lang), row in data.items():
        if s in ("fit", "risk", "mix_fit", "mix_risk"):
            continue
        _, wrong, valid = row
        p = confidence(row)
        prior = counts(score(row, old), 0.95, 0.05) if old else None
        print(
            json.dumps(
                dict(
                    seed=seed,
                    arm=name,
                    split=s,
                    lang=lang,
                    regime=regime,
                    n=len(valid),
                    valid=int(valid.sum()),
                    optimal=int((~wrong & valid).sum()),
                    accepted=counts(p, t, 0.05),
                    fixed=counts(p, 0.95, 0.05),
                    prior=prior,
                )
            ),
            flush=True,
        )


def main():
    dataset = groups()
    table = vectors([g[1] for items in dataset.values() for g in items])
    for seed in SEEDS:
        _, m, _, _, ds = components(seed)
        mem = memory(seed, ds)
        models = {"teacher": None, **{k: student(seed, k) for k in ("old", "decision", "control")}}
        data = {}
        for key, items in dataset.items():
            results = [evaluate(g, models, m, mem, table) for g in items]
            data[key] = {k: cat([r[k] for r in results]) for k in models}
        for k in models:
            for robust in (False, True):
                fit(seed, k, {g: items[k] for g, items in data.items()}, robust)


if __name__ == "__main__":
    main()
