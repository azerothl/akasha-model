"""Diagnostic only. Filter before tokenizing both the prior and the native encoder."""

import json
import sys
from pathlib import Path

from adaptive_official import SEEDS, partitions
from coadapt_official import frozen_policy
from coadapt_stress import factory, masked
from jointcast_stress import main as stress

from akasha_model.turns import Provenance, Speaker, indices


def early_service(seed, ds, samples):
    svc = factory(seed, ds, samples)
    # The input rows have already passed through the selector exactly once.
    svc.preprocessors = {}
    return svc


def main(folder):
    ranker, speaker, state = frozen_policy(SEEDS[0])
    for seed in SEEDS[1:]:
        _, _, other = frozen_policy(seed)
        assert other["ranker"] == state["ranker"] and other["speaker"] == state["speaker"]
    external = Provenance(ranker, speaker)
    # Independent control for transfer from short support messages to typed cases.
    parts = partitions(folder)
    examples = [
        (indices(m["text"]), m["role"] == "customer")
        for row in parts["train"]
        for m in row["context"].get("thread", ())
        if m.get("role") in ("customer", "agent")
    ]
    local = Provenance(ranker, Speaker.fit(examples))
    print(json.dumps(dict(training_turns=len(examples))), flush=True)

    def prepare(rows, view):
        variant = "speaker" if view == "local" else view
        model = local if view == "local" else external
        selected = [model.filter(row) for row in masked(rows, variant)]
        if variant == "speaker":
            histories = [r["context"]["thread"] for r in selected if "thread" in r["context"]]
            total = hits = 0
            for row, thread in zip(
                (r for r in rows if "thread" in r["context"]), histories, strict=True
            ):
                n = len(row["context"]["thread"])
                if n >= 3:
                    total += 1
                    hits += int(thread[-1]["timestamp"] == n - 1)
            print(json.dumps(dict(view=view, restored=hits, n=total)), flush=True)
        else:
            assert all(a["context"] == b["context"] for a, b in zip(selected, rows, strict=True))
        yield from selected

    stress(
        folder,
        factory=early_service,
        views=("authority", "shift", "speaker", "local"),
        transform=prepare,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
