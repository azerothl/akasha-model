"""Frozen comparison and replay on the official typed-decision partitions."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS
from jointcast_fit import KINDS, ROOT, Candidate
from relay_official import inputs, replay, service
from repair_fit import Repaired
from repair_official import qualify
from stream_official import paired_intervals

ARMS = ("v0", "plain", "fix", "continued", *KINDS)
PAIRS = (
    ("fix", "v0"),
    ("continued", "v0"),
    ("three", "again"),
    ("time", "three"),
    ("robust", "three"),
    ("joint", "time"),
    ("joint", "robust"),
    *((k, b) for k in KINDS for b in ("v0", "continued", "fix")),
)


def build(seed, ds, samples, arms=ARMS):
    candidates = {k: Candidate(seed, k, ds) for k in KINDS}
    candidates["continued"] = Repaired(seed, "continued", ds)
    return service(seed, ds, samples, base=arms, arms=arms, candidates=candidates)


@torch.no_grad()
def main(folder, frozen):
    parts, ds, items = inputs(folder)
    records = {k: [] for k in ARMS}
    for seed in SEEDS:
        path = ROOT / f"policy-{seed}.json"
        svc = build(seed, ds, items["test"])
        if frozen:
            replay(seed, svc, items, parts, json.loads(path.read_text(encoding="utf8")))
        else:
            state = qualify(seed, svc, items, parts, records, cascade=False)
            path.write_text(json.dumps(state), encoding="utf8")
        del svc
    if not frozen:
        paired_intervals(records, PAIRS, ds, parts["test"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--replay" in sys.argv[2:])
