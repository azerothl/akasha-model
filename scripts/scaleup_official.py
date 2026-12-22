"""Run the same graph replay with the full-pass training arms."""

import sys
from pathlib import Path

from delta_fit import student
from scaleup_fit import KINDS, ROOT, trained
from stream_fit import restore_net
from stream_official import E5, Experiment, run


class FullPass(Experiment):
    directory = ROOT
    base = ("v0", *E5, "decision", "joint", *KINDS)
    limited = {"combined": "joint", "budget": "gain", "quick": "compact"}
    routed = {"open": "joint", "select": "gain", "small": "compact"}
    pairs = (
        ("open", "v0"),
        ("select", "open"),
        ("small", "open"),
        ("gain", "order"),
        ("order", "scale"),
        ("scale", "joint"),
        ("gain", "joint"),
        ("compact", "decision"),
        ("budget", "combined"),
        ("quick", "decision"),
        ("select", "v0"),
        ("plain", "select"),
    )

    def students(self, seed, tasks=None):
        return {
            "old": None,
            "decision": student(seed, "decision"),
            "joint": restore_net(seed, "joint"),
            **{k: trained(seed, k) for k in KINDS},
        }


class Exploratory(FullPass):
    """Separate policies for the post-hoc route on the best native ablation."""

    directory = ROOT / "probe"
    base = ("v0", *E5, "decision", "joint", "scale")
    limited = {"capped": "scale"}
    routed = {"open": "joint", "scaled": "scale"}
    pairs = (
        ("scaled", "open"),
        ("scaled", "scale"),
        ("scale", "open"),
        ("capped", "decision"),
        ("scaled", "v0"),
    )


if __name__ == "__main__":
    experiment = Exploratory() if "--probe" in sys.argv[2:] else FullPass()
    experiment.directory.mkdir(exist_ok=True, parents=True)
    run(Path(sys.argv[1]), frozen="--replay" in sys.argv[2:], experiment=experiment)
