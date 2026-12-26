"""Encode shuffled status phrases with the locally cached multilingual E5 checkpoint."""

import random
from pathlib import Path

import torch
from plan_cases import cases
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

OUT = Path("runs/semantic")
# Only the first four phrase sets appear in optimization.
VIEWS = [
    ("unverified", "verified", "pending", "approved", "open", "blocked"),
    (
        "verification outstanding",
        "verification complete",
        "waiting for consent",
        "consent received",
        "processing permitted",
        "processing forbidden",
    ),
    ("non vérifié", "vérifié", "en attente", "approuvé", "ouvert", "bloqué"),
    (
        "contrôle à faire",
        "contrôle terminé",
        "accord en suspens",
        "accord reçu",
        "traitement possible",
        "traitement interdit",
    ),
    ("unchecked", "validated", "awaiting", "authorized", "available", "frozen"),
    (
        "à contrôler",
        "vérification effectuée",
        "autorisation attendue",
        "autorisation accordée",
        "dossier accessible",
        "dossier suspendu",
    ),
    ("sin verificar", "verificado", "pendiente", "aprobado", "abierto", "bloqueado"),
]


def variants(rows, view, words=None):
    words = words or VIEWS[view]
    mapping = dict(zip(VIEWS[0], words, strict=True))
    out = []
    for r in rows:
        utterance = r["context"]["utterance"]
        title, body = utterance.split(". ", 1)
        parts = [mapping[w] for w in body.split(" / ")]
        if view not in (0, 4):
            random.Random(title + str(view)).shuffle(parts)
        out.append(dict(r, context={"utterance": title + ". " + " / ".join(parts)}))
    return out


@torch.no_grad()
def embed(phrases=None):
    directory = "runs/latent/e5"
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True).cuda().eval()
    phrases = phrases or [s for view in VIEWS for s in view]
    chunks = []
    for i in range(0, len(phrases), 256):
        inputs = tok(
            ["query: " + s for s in phrases[i : i + 256]], padding=True, return_tensors="pt"
        ).to("cuda")
        hidden = model(**inputs).last_hidden_state
        mask = inputs.attention_mask[..., None]
        pooled = F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)
        chunks.append(pooled)
    pooled = torch.cat(chunks)
    return dict(zip(phrases, pooled, strict=True))


def datasets(host=None):
    train, y, _ = cases(("invoice", "return", "account", "booking"), 71, 24)
    test, z, _ = cases(("shipment", "subscription"), 199, 24, host=host)
    return train, y, test, z


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    vectors = embed()
    train, _, test, _ = datasets()
    result = []
    for rows, indices in ((train, range(4)), (test, (0, 4, 5, 6))):
        views = []
        for i in indices:
            parts = [
                r["context"]["utterance"].split(". ", 1)[1].split(" / ") for r in variants(rows, i)
            ]
            views.append(
                torch.stack([torch.stack([vectors[p] for p in clauses]) for clauses in parts])
            )
        result.append(torch.stack(views))
    torch.save(result, OUT / "phrases.pt")


if __name__ == "__main__":
    main()
