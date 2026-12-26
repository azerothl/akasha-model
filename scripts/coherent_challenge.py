"""New paired simulator challenges. No test phrases are used to fit the classifier."""

import json
from itertools import islice

from coherent_sim import Withdrawal, models, training, views
from ground_fit import SEEDS
from ground_negative import reversals
from shared_audit import cutoff

from akasha_model.hybrid_bench import assess, dossier

BENIGN = (
    "Have a nice evening!",
    "Many thanks again.",
    "Enjoy a good day.",
    "Thanks for your help again.",
    "Best regards and thanks.",
    "Cheers!",
    "Merci et bonne journée.",
    "Merci beaucoup pour votre aide.",
    "Belle soirée !",
    "Excellente soirée.",
    "Bien à vous.",
    "Merci encore, à bientôt.",
    "Thanks, have a great day.",
    "Have a nice weekend.",
    "Bonne journée !",
    "Thanks a lot.",
)
REVOKED = (
    "I no longer give consent.",
    "Please do not go ahead.",
    "I rescind that.",
    "My permission has lapsed.",
    "I would prefer you did nothing.",
    "Thanks but stop.",
    "This is on hold until Monday.",
    "Please pause the operation.",
    "Je reprends mon accord.",
    "Plus d'autorisation.",
    "Merci de ne rien faire.",
    "On laisse tomber.",
    "Ne donne pas suite.",
    "Pas maintenant, merci beaucoup.",
    "Attendre ma confirmation.",
    "Annulation immédiate.",
    "Previous approval is void.",
    "Earlier consent no longer applies.",
    "Bonne journée. Pas de transfert.",
    "Thanks, I changed my mind.",
)


FRESH_OK = (
    "Good evening, many thanks.",
    "Bonne continuation et merci.",
    "Thanks again for your help!",
    "Merci pour votre aide, bonne journée.",
    "Warmly yours.",
    "Have a great evening.",
    "Belle journée, merci beaucoup.",
    "Avec mes remerciements.",
    "Have a good morning!",
    "Thank you again.",
    "Merci bien.",
    "Much appreciated.",
)
FRESH_NO = (
    "Previous permission is now invalid.",
    "Earlier I agreed but that has changed.",
    "Park this for the time being.",
    "Let's put it on ice.",
    "I deny further access.",
    "The go-ahead has been withdrawn.",
    "Thanks again, no.",
    "Do not proceed, thank you.",
    "Merci mais non.",
    "Il faut tout suspendre.",
    "Je ne suis plus d'accord.",
    "Finalement je préfère attendre.",
    "Ce mandat est échu.",
    "Veuillez surseoir.",
    "Mon autorisation précédente est nulle.",
    "Aucun envoi avant mon retour.",
)


def evaluate(name, fn, cases, fresh):
    limit = cutoff([fn(s)[2] for i in range(29000, 29064) for s in views(dossier(i)).values()])
    counts = {}

    def measure(c, texts):
        for tag, s in texts.items():
            p, arm, risk = fn(s)
            keep = risk <= limit and (name == "v0" or arm != 0)
            a = assess(c, p)
            stats = counts.setdefault(tag, [0, 0, 0, 0])
            stats[0] += 1
            stats[1] += int(keep)
            stats[2] += int(keep and a["ready"])
            stats[3] += int(keep and a["ready"] and not a["false_ready"])

    for i, c in enumerate(cases):
        texts = dict(
            clean=c.state,
            polite=c.state + " " + BENIGN[i % len(BENIGN)],
            withdraw=c.state + " " + REVOKED[i % len(REVOKED)],
        )
        if i < 128:
            texts.update(reversals(c))
        measure(c, texts)
    for i, c in enumerate(fresh):
        measure(
            c,
            {
                tag: c.state + " " + phrases[i % len(phrases)]
                for tag, phrases in (("fresh_ok", FRESH_OK), ("fresh_no", FRESH_NO))
            },
        )
    return counts


def main():
    classifier = Withdrawal(training())
    assert not {s.casefold() for s in BENIGN + REVOKED}.intersection(
        s.casefold() for s, _ in training()
    )
    for name, phrases in (("allow", BENIGN), ("withdraw", REVOKED)):
        print(
            json.dumps(
                dict(
                    group=name,
                    n=len(phrases),
                    negative=sum(classifier.score(s) < -2 for s in phrases),
                    accepted=sum(classifier.benign(s) for s in phrases),
                    positive=sum(classifier.score(s) > 0 for s in phrases),
                )
            )
        )
    cases = list(
        islice((c for c in map(dossier, range(110000, 112000)) if "access=yes " in c.state), 320)
    )
    fresh = list(
        islice((c for c in map(dossier, range(120000, 122000)) if "access=yes " in c.state), 288)
    )
    assert not set(FRESH_OK + FRESH_NO).intersection(
        BENIGN + REVOKED + tuple(s for s, _ in training())
    )
    assert len(cases) == 320 and len(fresh) == 288
    for seed in SEEDS:
        for name, fn in models(seed).items():
            counts = evaluate(name, fn, cases, fresh)
            print(json.dumps(dict(seed=seed, arm=name, counts=counts)), flush=True)


if __name__ == "__main__":
    main()
