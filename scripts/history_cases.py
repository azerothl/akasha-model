"""Independent event streams with trusted corrections, withdrawals and stale reports."""

import random
from time import perf_counter

import torch
from compact_fit import NEGATED
from plan_cases import cases
from semantic_data import VIEWS
from utility_fit import ROUTER
from utility_stress import FRESH

from akasha_model.event_log import EventLog, Observation

FIELDS = ("identity", "permission", "hold")
AUTH = {field: ("registry", "review") for field in FIELDS}
DOMAINS = {
    "fit": ("catalog", "support"),
    "risk": ("rental", "insurance"),
    "confirm": ("onboarding", "returns", "booking", "leasing"),
    "test": ("claims", "settlement", "delivery", "renewals"),
}
HELD = [
    (
        "review incomplete",
        "inspection finished",
        "approval outstanding",
        "consent on record",
        "no restriction",
        "processing suspended",
    ),
    (
        "vérification requise",
        "identité contrôlée",
        "en attente de décision",
        "aval obtenu",
        "aucun obstacle",
        "traitement bloqué",
    ),
    (
        "control necesario",
        "control finalizado",
        "sin consentimiento",
        "permiso recibido",
        "paso libre",
        "servicio suspendido",
    ),
]
STYLES = {
    "fit": VIEWS[:4] + ROUTER,
    "risk": VIEWS[:4] + VIEWS[4:] + [NEGATED],
    "confirm": VIEWS[:1]
    + HELD
    + [
        (
            "identity not checked",
            "identity confirmed",
            "consent pending",
            "permission granted",
            "free to proceed",
            "operations halted",
        ),
        (
            "identit\u00e9 non valid\u00e9e",
            "contr\u00f4le positif",
            "autorisation en attente",
            "demande accept\u00e9e",
            "voie libre",
            "acc\u00e8s suspendu",
        ),
        (
            "persona sin verificar",
            "persona verificada",
            "pendiente de permiso",
            "solicitud aceptada",
            "sin bloqueo",
            "cuenta retenida",
        ),
    ],
    "test": VIEWS[:1] + FRESH + HELD,
}
FAULTS = ("withdraw", "expired", "dispute", "future", "spoof", "stale", "correction", "ordinary")


def stream(rng, length, bits, styles, fault):
    field = rng.randrange(3)
    timeline = []
    expected = {}

    def word(i, b):
        return rng.choice(styles)[2 * i + b]

    # Generate a random path conditioned on the desired terminal flags.
    for t in range(length - 4):
        i = rng.randrange(3)
        source = rng.choice(("registry", "review", "untrusted"))
        timeline.append(Observation(FIELDS[i], source, t, word(i, rng.randrange(2))))
    for i, b in enumerate(bits):
        value = word(i, 1 - b if fault == "correction" and field == i else b)
        timeline.append(Observation(FIELDS[i], "registry", length, value))
        expected[FIELDS[i]] = value
    key = FIELDS[field]
    other = word(field, 1 - bits[field])
    final = word(field, bits[field])
    if fault == "withdraw":
        last = Observation(key, "registry", length + 1, None)
        expected[key] = None
    elif fault == "expired":
        last = Observation(key, "registry", length + 1, final, length + 2)
        expected[key] = None
    elif fault == "dispute":
        last = Observation(key, "review", length, other)
        expected[key] = None
    elif fault == "future":
        last = Observation(key, "registry", length + 4, other)
    elif fault == "spoof":
        last = Observation(key, "untrusted", length + 1, other)
    elif fault == "stale":
        last = Observation(key, "registry", length - 1, other)
    else:
        last = Observation(key, "review", length + 1, final)
        expected[key] = final
    timeline.append(last)
    rng.shuffle(timeline)
    log = EventLog(AUTH)
    for i, event in enumerate(timeline):
        log.append(event)
        if i == length // 2 - 1:
            log = EventLog.restore(log.snapshot(), AUTH)
    start = perf_counter()
    resolved = log.resolve(length + 2)
    elapsed = 1000 * (perf_counter() - start)
    assert resolved == expected
    latest = {e.field: e.value for e in timeline}
    return resolved, latest, elapsed


def generate(split):
    seed = {"fit": 873, "risk": 941, "test": 1091, "confirm": 2027}[split]
    return histories(DOMAINS[split], STYLES[split], seed)


def histories(domains, styles, seed):
    rng = random.Random(seed)
    result = []
    for length in (8, 16, 32):
        hosts = []
        rows, y, _ = cases(domains, seed + length, 10, host=hosts)
        faults = list(FAULTS) * (len(rows) // len(FAULTS))
        rng.shuffle(faults)
        resolved, latest, active, times = [], [], [], []
        for row, bits, fault in zip(rows, hosts, faults, strict=True):
            current, naive, elapsed = stream(rng, length, bits, styles, fault)
            times.append(elapsed)
            active.append(all(current.values()))
            order = list(FIELDS)
            rng.shuffle(order)
            for dst, values in ((resolved, current), (latest, naive)):
                title = row["context"]["utterance"].split(". ", 1)[0]
                text = title + ". " + " / ".join(values[k] or "unknown" for k in order)
                dst.append(dict(row, context={"utterance": text}))
        result.append(
            (
                length,
                resolved,
                latest,
                torch.tensor(hosts, device="cuda"),
                y,
                torch.tensor(active, device="cuda"),
                times,
            )
        )
    return result
