"""Compare historical checkpoints, adaptive trajectories and native cross-fitted models."""

import sys
from pathlib import Path

from branch_fit import reference
from branch_native import ROOT
from branch_roll import adaptive
from foresight_roll import ORIGINS, frozen
from history_fit import features
from latent_fit import load
from scaleup_fit import trained
from stream_official import E5, Experiment, run

from akasha_model.branch import NativeNCM, Specialist
from akasha_model.refeed import evidence_features


class Direct:
    """The standalone path consumes trigrams and schema only."""

    needs_prior = False

    def __init__(self, seed, origin, ds):
        state = load(ROOT / f"native-{origin}-{seed}.pt")
        assert list(ds) == state["tasks"] and state["origin"] == origin
        self.net = NativeNCM(origin, len(ds)).cuda()
        self.net.load_state_dict(state["model"])
        self.net.eval().requires_grad_(False)
        self.index = {t: i for i, t in enumerate(ds)}
        self.state = state

    def __call__(self, name, read, ids, prior):
        t = self.index[name]
        state = self.state
        scores, _ = self.net(
            t, ids, read.options, state["bias"][name], state["bank"], state["codes"]
        )
        w = state["risk"]
        return scores, evidence_features(scores, read.options) @ w[:6] + w[6 + t]


class Variant:
    def __init__(self, base, predict, specialist=None, weight=None):
        self.base = base
        self.predict = predict
        self.specialist = specialist
        self.weight = weight

    def __call__(self, name, read, ids, prior):
        t = self.base.index[name]
        x = self.base.encoder(ids)
        future = self.predict(x)
        anchor = read(features("plain", None, None, x, None), prior)
        scores, _ = self.base.head(t, x, future, anchor, read.options, False)
        if self.specialist is not None:
            scores = self.specialist(t, x, future, scores, read.options)[0]
        if self.weight is None:
            return scores, None
        z = evidence_features(scores, read.options)
        return scores, z @ self.weight[:6] + self.weight[6 + t]


class Branch(Experiment):
    directory = ROOT
    anchors = ("greedy", "short")
    base = (
        "v0",
        *E5,
        *ORIGINS,
        "greedy",
        "short",
        "fork",
        "fix",
        "both",
        "combined",
        "cfork",
        "cfix",
        "cboth",
        "ccombined",
        "direct",
        "light",
    )
    limited = {}
    routed = {"scaled": "scale"}
    pairs = (
        ("greedy", "v0"),
        ("short", "v0"),
        ("fork", "greedy"),
        ("fix", "greedy"),
        ("combined", "greedy"),
        ("combined", "v0"),
        ("combined", "plain"),
        ("combined", "scale"),
        ("cfork", "short"),
        ("cfix", "short"),
        ("ccombined", "short"),
        ("ccombined", "v0"),
        ("ccombined", "compact"),
        ("direct", "v0"),
        ("light", "v0"),
        ("direct", "greedy"),
        ("light", "short"),
    )

    def students(self, seed, tasks):
        enc = {k: trained(seed, k).requires_grad_(False) for k in ORIGINS}
        candidates = {}
        for origin, key, prefix, standalone in (
            ("scale", "greedy", "", "direct"),
            ("compact", "short", "c", "light"),
        ):
            roll = frozen(seed, origin)
            base, predict = reference(seed, origin, tasks, enc[origin], roll)
            gate = adaptive(seed, origin, roll)
            state = load(ROOT / f"delta-{origin}-{seed}.pt")
            assert state["tasks"] == list(tasks)
            specialist = Specialist(len(tasks)).cuda()
            specialist.load_state_dict(state["specialist"])
            specialist.eval().requires_grad_(False)
            direct = Direct(seed, origin, tasks)
            candidates[key] = base
            candidates[standalone] = direct
            candidates[prefix + "fork"] = Variant(base, gate)
            candidates[prefix + "fix"] = Variant(base, predict, specialist)
            candidates[prefix + "both"] = Variant(base, gate, specialist)
            candidates[prefix + "combined"] = Variant(base, gate, specialist, direct.state["risk"])
        return {"old": None, **enc, "candidates": candidates}


if __name__ == "__main__":
    run(Path(sys.argv[1]), frozen="--replay" in sys.argv[2:], experiment=Branch())
