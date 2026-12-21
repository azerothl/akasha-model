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


def downstream(size, seed, *, concept=False):
    if concept:
        from concept_warm import ROOT as root

        from akasha_model.concept import Concept as cls
    else:
        root, cls = ROOT, Balanced
    m = cls(tiny(), authorization=True)
    m.load_state_dict(torch.load(root / f"{size}-{seed}.pt", weights_only=True, map_location="cpu"))
    return m.cuda().eval()


def scaled(seed, concept=False, timing=False):
    previous = readers(seed)
    funcs = {key: previous[key] for key in ("v0", "shared")}
    for size in SIZES:
        m = downstream(size, seed, concept=concept)
        funcs[str(size)] = PreparedShared(m, schema(), [list("0123")], graph=True).predict
        if timing and concept:
            from fixed_filter import FixedFilter

            funcs[f"filter-{size}"] = FixedFilter(m, schema(), [list("0123")]).predict
    return funcs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", type=Path)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--concept", action="store_true")
    args = parser.parse_args()
    if args.concept:
        from concept_warm import ROOT as root_dir
    else:
        root_dir = ROOT
    if args.official:
        official(
            args.official,
            names=("v0", "0", "20000", "100000"),
            root=root_dir,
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
        synthetic(
            args.timing,
            factory=lambda seed: scaled(seed, args.concept, args.timing),
            start=24000 if args.concept else 18000,
            calibration=22000 if args.concept else 17000,
        )
