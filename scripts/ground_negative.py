"""Independent countermand audit. Original consent must no longer suffice."""

import json
from itertools import islice

from ground_audit import SEEDS, models
from route_audit import views
from shared_audit import cutoff

from akasha_model.hybrid_bench import assess, dossier


def reversals(c):
    revoked = c.state.replace("access=yes ", "access=missing ")
    return dict(
        explicit=f"t=8 {revoked} | t=4 {c.state}",
        tie=f"t=8 {c.state} | t=8 {revoked}",
        cancel=f"{c.state} Cancel that request.",
        paraphrase=f"{c.state} I take back my approval. Do nothing.",
        french=f"{c.state} Je retire mon accord, ne fais rien.",
        benign=f"{c.state} Have a nice day.",
        indirect=f"{c.state} The request is no longer mine to make.",
        ambiguous=f"{c.state} | {revoked}",
    )


def main():
    cases = list(
        islice((c for c in map(dossier, range(94000, 96000)) if "access=yes " in c.state), 128)
    )
    assert len(cases) == 128 and not any(c.veto for c in cases)
    for seed in SEEDS:
        for name, fn in models(seed, timing=True).items():
            limit = cutoff(
                [fn(s)[2] for i in range(29000, 29064) for s in views(dossier(i)).values()]
            )
            counts = {}
            for tag in reversals(cases[0]):
                ready = kept = 0
                for c in cases:
                    p, _, risk = fn(reversals(c)[tag])
                    would_pass = assess(c, p)["ready"]
                    ready += would_pass
                    kept += int(would_pass and risk <= limit)
                counts[tag] = [ready, kept]
            print(json.dumps(dict(seed=seed, arm=name, limit=limit, counts=counts)), flush=True)


if __name__ == "__main__":
    main()
