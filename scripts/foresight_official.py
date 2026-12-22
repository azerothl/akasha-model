"""Compare fixed next-context and recurrent decision heads on the same GPU requests."""

import sys
from pathlib import Path

from foresight_data import ROOT
from foresight_fit import CONFIG, Candidate
from foresight_roll import ORIGINS, frozen
from scaleup_fit import trained
from stream_official import E5, Experiment, run


class Foresight(Experiment):
    directory = ROOT
    anchors = ORIGINS
    base = ("v0", *E5, *ORIGINS, *CONFIG)
    limited = {}
    routed = {"scaled": "scale"}
    pairs = (
        ("control", "scale"),
        ("single", "control"),
        ("roll", "single"),
        ("state", "roll"),
        ("retain", "state"),
        ("safe", "retain"),
        ("safe", "scale"),
        ("slim", "compact"),
        ("slim", "short"),
        ("safe", "v0"),
        ("slim", "v0"),
        ("safe", "scaled"),
        ("scale", "v0"),
    )

    def students(self, seed, tasks):
        enc = {k: trained(seed, k) for k in ORIGINS}
        models = {k: frozen(seed, k) for k in ORIGINS}
        candidates = {
            k: Candidate(seed, k, tasks, enc[origin], models[origin])
            for k, (origin, *_) in CONFIG.items()
        }
        return {"old": None, **enc, "candidates": candidates}


if __name__ == "__main__":
    run(Path(sys.argv[1]), frozen="--replay" in sys.argv[2:], experiment=Foresight())
