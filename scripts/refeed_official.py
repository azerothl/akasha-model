"""Frozen GPU comparison of feedback, protected decisions and cross-fitted risk."""

import sys
from pathlib import Path

from foresight_fit import Candidate as Previous
from foresight_roll import ORIGINS, frozen
from refeed_fit import CONFIG, Candidate
from refeed_roll import ROOT, predictors
from scaleup_fit import trained
from stream_official import E5, Experiment, run


class Refeed(Experiment):
    directory = ROOT
    anchors = ORIGINS
    base = ("v0", *E5, *ORIGINS, "safe", "short", "slim", *CONFIG)
    limited = {}
    routed = {"scaled": "scale"}
    pairs = (
        ("greedy", "scale"),
        ("soft", "greedy"),
        ("select", "soft"),
        ("guard", "safe"),
        ("guard", "scale"),
        ("guard", "v0"),
        ("guard", "scaled"),
        ("tiny", "short"),
        ("small", "tiny"),
        ("protected", "small"),
        ("protected", "slim"),
        ("protected", "compact"),
        ("protected", "v0"),
        ("protected", "guard"),
        ("scale", "v0"),
    )

    def students(self, seed, tasks):
        enc = {k: trained(seed, k) for k in ORIGINS}
        models = {k: frozen(seed, k) for k in ORIGINS}
        pred = {k: predictors(k, seed, models[k]) for k in ORIGINS}
        candidates = {
            k: Candidate(seed, k, tasks, enc[origin], pred[origin][mode])
            for k, (origin, mode, *_) in CONFIG.items()
        }
        for k, origin in (("safe", "scale"), ("short", "compact"), ("slim", "compact")):
            candidates[k] = Previous(seed, k, tasks, enc[origin], models[origin])
        return {"old": None, **enc, "candidates": candidates}


if __name__ == "__main__":
    run(Path(sys.argv[1]), frozen="--replay" in sys.argv[2:], experiment=Refeed())
