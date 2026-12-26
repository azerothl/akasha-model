"""Check predicted contexts and process transfer without the decision-only residuals."""

import sys
from pathlib import Path

from relay_transfer import main as transfer
from repair_fit import STUDENTS, restore
from repair_folds import ROOT


def compacts(seed, ds):
    for kind in ("soft", *STUDENTS, "proxy"):
        model, _ = restore(seed, kind, ds)
        yield kind, model.net.encoder, model.net.first


if __name__ == "__main__":
    transfer(Path(sys.argv[1]), compacts, ROOT)
