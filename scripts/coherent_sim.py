"""GPU ablation using frozen source weights and an explicit revision fast path."""

import argparse

from distill_audit import VerifiedFilter
from ground_audit import Temporal, build, novel, readers, schema, synthetic, temporal, views

from akasha_model.withdrawal import Withdrawal, active_record


def training():
    positive = [
        "do not send",
        "ignore the request",
        "please stop now",
        "i revoke permission",
        "take my consent back",
        "we withdraw approval",
        "i changed my mind",
        "no more access",
        "cancel it",
        "hold everything",
        "permission expired",
        "no longer approved",
        "je retire mon autorisation",
        "annule la demande",
        "ne pas envoyer",
        "je refuse",
        "mon accord est caduc",
        "renonce à cet envoi",
        "attends mon feu vert",
        "rien pour le moment",
        "surtout pas maintenant",
        "pas de transfert",
        "i object",
        "revoke access now",
    ]
    negative = [
        "thank you",
        "many thanks",
        "have a great morning",
        "enjoy a nice break",
        "good day",
        "thanks for your help",
        "best regards",
        "have a good evening",
        "thanks again",
        "merci beaucoup",
        "bonne soirée",
        "belle journée",
        "bon week-end",
        "merci pour votre aide",
        "à bientôt",
        "bien cordialement",
        "excellente journée",
        "merci encore",
        "bonne continuation",
    ]
    return (
        [(s, 0) for s in negative]
        + [(s, 1) for s in positive]
        + [
            (a + " " + b, 1)
            for a in ("thanks", "merci", "best regards", "bonne journée")
            for b in positive
        ]
    )


class Fast(VerifiedFilter):
    def __init__(self, *args, **kwargs):
        self.classifier = Withdrawal(training())
        super().__init__(*args, **kwargs)

    def predict(self, state):
        chosen = active_record(state, self.classifier)
        if chosen is None:
            return super().predict(state)[0], 0, 1.0
        return super().predict(chosen)

    select = Temporal.select


def models(seed):
    m = build(seed, True)
    args = (m, schema(), [list("0123")])
    return {
        "v0": readers(seed)["v0"],
        "source": Temporal(*args).predict,
        "fast": Fast(*args).predict,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["standard", "history", "temporal"], default="standard")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    start, fn = {
        "standard": (101000, views),
        "history": (102000, novel),
        "temporal": (103000, temporal),
    }[args.suite]
    synthetic(args.timing, factory=models, start=start, calibration=29000, test_views=fn)
