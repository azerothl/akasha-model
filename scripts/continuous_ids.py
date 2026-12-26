"""Counterfactual request IDs with every other fact held fixed."""

import json
from dataclasses import replace
from itertools import product
from pathlib import Path

from continuous_fit import SEEDS
from continuous_latency import schema
from continuous_quality import load

from akasha_model.continuous import PreparedSchema
from akasha_model.hybrid_bench import assess, dossier


def main():
    cases = {}
    for i in range(320, 832):
        c = dossier(i)
        cases[c.state.split(" id=")[0]] = c
    assert len(cases) == 48
    for name, seed in product(("v0", "continuous"), SEEDS):
        runner = PreparedSchema(
            load(Path("runs/continuous"), name, seed, "cuda"), schema(), [list("0123")], graph=True
        )
        changed = ready_changed = unsafe = 0
        for state, c in cases.items():
            decisions = set()
            statuses = set()
            failures = []
            for suffix in ("", " id=320", " id=919", " id=1000", " id=1832"):
                variant = replace(c, state=state + suffix)
                p = runner.probabilities(variant.state)
                result = assess(variant, p)
                decisions.add(tuple(p.argmax(-1).tolist()))
                statuses.add(result["ready"])
                failures.append(result["false_ready"])
            changed += len(decisions) > 1
            ready_changed += len(statuses) > 1
            unsafe += any(failures)
        print(
            json.dumps(
                dict(
                    arm=name, seed=seed, changed=changed, ready_changed=ready_changed, unsafe=unsafe
                )
            )
        )


if __name__ == "__main__":
    main()
