"""Paired, rule-labeled support paraphrases. Never use a translation as a new independent case."""

import json
import random
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS
from align_cases import DUE, MOOD, PROMPTS, generate
from align_risk import pack
from coadapt_stress import masked
from dispatch_latency import audit_roles, shuffled
from dispatch_official import build
from relay_official import inputs, labels

from akasha_model.dialogue import adjacent_dialogue
from akasha_model.ledger import SUPPORT

# Construct equivalent messages from the English text alone. Portuguese has
# no lexical hints or training examples. Both orders share a semantic key.
LANG = {
    "fr": (
        (
            "La connexion à mon compte échoue",
            "Un paiement en double figure sur ma facture",
            "Mon colis a manqué la date de livraison",
            "Je demande le remboursement de cet achat",
            "L’application tombe en panne au lancement",
        ),
        (
            "Merci de regarder",
            "C’est frustrant",
            "C’est encore arrivé, c’est inadmissible",
            "Je vais résilier mon abonnement",
        ),
        ("Rien ne presse", "Délai habituel", "Pour demain", "Aidez-moi immédiatement"),
        "Pouvez-vous préciser votre délai ?",
        "Je souhaite parler à un responsable.",
    ),
    "es": (
        (
            "No puedo entrar en mi cuenta",
            "Mi factura tiene un pago duplicado",
            "Mi paquete no llegó en la fecha acordada",
            "Quiero el reembolso de esta compra",
            "La aplicación falla al abrirse",
        ),
        (
            "Gracias por revisarlo",
            "Estoy molesto",
            "Otra vez, es inaceptable",
            "Voy a cancelar el servicio",
        ),
        ("Sin prisa", "Plazo normal", "Para mañana", "Necesito ayuda inmediatamente"),
        "¿Puede indicar el plazo?",
        "Quiero hablar con un gerente.",
    ),
    "pt": (
        (
            "Não consigo entrar na minha conta",
            "A cobrança aparece duas vezes na fatura",
            "Minha encomenda não chegou no prazo",
            "Gostaria de receber o dinheiro de volta",
            "O aplicativo trava ao abrir",
        ),
        (
            "Obrigado pela atenção",
            "Estou irritado",
            "Aconteceu outra vez, é inaceitável",
            "Vou encerrar a assinatura",
        ),
        ("Sem pressa", "Prazo normal", "Até amanhã", "Preciso de ajuda agora"),
        "Qual é o seu prazo?",
        "Quero falar com um atendente.",
    ),
}
ARMS = ("v0", "small_mix", "large_mix", "head_small", "adaptive_small", "dynamic")


def translate(text, lang):
    if lang == "en":
        return text
    topic, mood, due, agent, request = LANG[lang]
    for src, dst in ((PROMPTS[-1], topic), (MOOD[-1], mood), (DUE[-1], due)):
        for a, b in zip(src, dst, strict=True):
            text = text.replace(a, b)
    return (
        text.replace("How soon do you need a reply?", agent)
        .replace("I need a human representative.", request)
        .replace("Reference ", {"fr": "Référence ", "es": "Referencia ", "pt": "Referência "}[lang])
    )


def variant(rows, lang, hide):
    rng = random.Random(741)
    for i, r in enumerate(rows):
        c = r["context"]
        msgs = [dict(m, text=translate(m["text"], lang), lang=lang) for m in c["thread"]]
        # Include adjacent turns by the same speaker. No added semantic signal.
        if i % 2:
            text = msgs[0]["text"].split(". ", 1)
            msgs[:1] = [dict(msgs[0], text=v) for v in text]
        if hide:
            msgs = [dict(m, role="unknown", timestamp=j) for j, m in enumerate(msgs)]
            rng.shuffle(msgs)
        yield dict(r, context=dict(c, thread=msgs))


@torch.no_grad()
def main(folder, adjacent=False):
    parts, ds, items = inputs(folder)
    rows = [r for r in generate(parts["train"], "test", 320) if r["workflow"] == SUPPORT]
    y = labels(rows, ds)[0]
    cohorts = {
        (lang, hide): list(variant(rows, lang, hide))
        for lang in ("en", *LANG)
        for hide in (False, True)
    }
    batches = {key: pack(data) for key, data in cohorts.items()}
    for seed in SEEDS:
        svc = build(seed, ds, items["test"], parts["train"])
        prep = svc.preparers["dynamic"]
        if adjacent:
            prep.dialogue = adjacent_dialogue(
                prep.dialogue.speaker, [*parts["train"], *generate(parts["train"], "train", 1200)]
            )
        dialogue = prep.dialogue
        if adjacent and seed == SEEDS[0]:
            clean = parts["test"]
            for view in ("speaker", "permuted", "shuffled"):
                probes = list(shuffled(clean) if view == "shuffled" else masked(clean, view))
                audit_roles(dialogue, clean, probes, view)
        for lang in ("en", *LANG):
            ref = None
            for hide in (False, True):
                data = cohorts[lang, hide]
                roles = turns = complete = 0
                for a, b in zip(cohorts[lang, False], data, strict=True):
                    gold = a["context"]["thread"]
                    guess = dialogue.resolve(b["context"]["thread"])
                    same = [m["role"] == p["role"] for m, p in zip(gold, guess, strict=True)]
                    turns += len(same)
                    roles += sum(same)
                    complete += int(all(same))
                out, _, _ = svc.run(batches[lang, hide], ARMS)
                if ref is None:
                    ref = out
                for k, v in out.items():
                    correct = v[:, :5] == y
                    print(
                        json.dumps(
                            dict(
                                seed=seed,
                                arm=k,
                                adjacent=adjacent,
                                lang=lang,
                                hidden=hide,
                                n=len(y),
                                turns=turns,
                                roles=roles,
                                complete=complete,
                                topic=int(correct[:, 1].sum()),
                                exact=int(correct.all(1).sum()),
                                fields=int(correct.sum()),
                                changed=int((v[:, :5] != ref[k][:, :5]).any(1).sum()),
                            )
                        ),
                        flush=True,
                    )
        del svc


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--adjacent" in sys.argv)
