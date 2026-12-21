"""CUDA scale study against System 1 and the previous shared router."""

import argparse
from pathlib import Path

import torch
from continuous_latency import schema
from scale_fit import ROOT, SIZES
from shared_audit import official, readers, synthetic

from akasha_model.balanced import Balanced
from akasha_model.hybrid import tiny
from akasha_model.shared import PreparedShared


def downstream(size, seed):
    m = Balanced(tiny(), authorization=True)
    m.load_state_dict(torch.load(ROOT / f"{size}-{seed}.pt", weights_only=True, map_location="cpu"))
    return m.cuda().eval()


def scaled(seed):
    previous = readers(seed)
    funcs = {key: previous[key] for key in ("v0", "shared")}
    for size in SIZES:
        m = downstream(size, seed)
        funcs[str(size)] = PreparedShared(m, schema(), [list("0123")], graph=True).predict
    return funcs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.official:
        official(
            args.official,
            names=("v0", "0", "20000", "100000"),
            root=ROOT,
            prefix="official-",
            comparisons=(
                ("0", "v0"),
                ("20000", "v0"),
                ("100000", "v0"),
                ("100000", "20000"),
                ("20000", "0"),
                ("100000", "0"),
            ),
        )
    else:
        synthetic(args.timing, factory=scaled, start=18000, calibration=17000)
