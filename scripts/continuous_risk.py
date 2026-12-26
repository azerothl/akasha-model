"""Check canonical serving and independent pilot risk. No production threshold writes."""

import json
from pathlib import Path

import torch
from continuous_fit import SEEDS
from continuous_latency import schema
from continuous_quality import load

from akasha_model.continuous import PreparedSchema
from akasha_model.hybrid_api import HybridScorer
from akasha_model.hybrid_bench import assess, dossier
from akasha_model.inference import decision_request_from_dict
from akasha_model.selective_risk import GateObservation, audit_threshold, fit_and_audit


def main():
    folder = Path("runs/continuous")
    qs = json.loads(json.dumps(schema()))
    groups = [list("0123")]
    for arm in ("v0", "continuous"):
        for seed in SEEDS:
            if arm == "continuous":
                scorer = HybridScorer(folder / f"continuous-{seed}.pt", "cuda")
                request = decision_request_from_dict(dict(context="initial", questions=qs))
                prepared = scorer.prepare(request, groups, graph=True)
            else:
                runner = PreparedSchema(load(folder, arm, seed, "cuda"), qs, graph=True)
            rows = []
            for i in range(320, 2368):
                c = dossier(i)
                if arm == "continuous":
                    answers = prepared.predict(c.state).answers
                    p = torch.zeros(5, 5)
                    for j, answer in enumerate(answers.values()):
                        values = list(answer["probabilities"].values())
                        p[j, : len(values)] = torch.tensor(values)
                else:
                    p = runner.probabilities(c.state)
                r = assess(c, p)
                rows.append(
                    GateObservation(
                        str(i),
                        r["confidence"],
                        bool(r["ready"]),
                        tuple(p.argmax(-1).tolist()[:2]) in {v[:2] for v in c.valid},
                    )
                )
            reference, cal, test = rows[:512], rows[512:1024], rows[1024:]
            print(
                json.dumps(
                    dict(
                        arm=arm,
                        seed=seed,
                        reference=audit_threshold(reference, 0.0),
                        fixed=audit_threshold(test, 0.0),
                        selective=fit_and_audit(cal, test),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
