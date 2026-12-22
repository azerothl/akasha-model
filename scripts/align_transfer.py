"""Check both directions before alignment, after folding, and after matched continuation."""

import sys
from pathlib import Path

from align_fit import KINDS, PARENTS, ROOT, Candidate, Parent
from coadapt_transfer import intrinsic
from relay_transfer import main as transfer
from repair_memory import main as shared


def students(seed, ds):
    for k in PARENTS:
        model = Parent(seed, k, ds).model
        yield k, model.net, model
    for k in KINDS:
        model = Candidate(seed, k, ds).model
        yield k, model.net, model


def models(seed, ds):
    pairs = list(students(seed, ds))
    for k, net, model in pairs:
        yield k, net.encoder, model
    for j, key in enumerate(("large", "small")):
        orig = pairs[j][1].encoder
        yield key + "_swap", orig, pairs[1 - j][2]
        yield key + "_init", orig, Candidate(seed, key + "_map", ds, initial=True).model


def encoders(seed, tasks):
    for k, net, _ in students(seed, sorted(tasks)):
        yield k, net.encoder


if __name__ == "__main__":
    if "--native" in sys.argv:
        intrinsic(students)
    elif "--memory" in sys.argv:
        shared(extended=True, model_factory=encoders)
    else:
        transfer(Path(sys.argv[1]), models, ROOT)
