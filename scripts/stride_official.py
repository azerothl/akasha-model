"""Frozen comparison of linked decisions, specialized and pooled NCM residuals."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from align_fit import Candidate
from blend_fit import ROOT as PARENT
from blend_official import build as previous
from blend_official import policy as base_policy
from blend_official import trainer as base_trainer
from bridge_transfer import candidate
from coadapt_official import report
from dispatch_fit import pack
from jointcast_report import records
from latent_latency import Replay
from relay_official import inputs, labels, replay
from repair_official import qualify
from stream_official import calibration_inputs, paired_intervals
from stride_fit import ROOT

from akasha_model.blend import TRACE, pool
from akasha_model.dispatch import facts
from akasha_model.ledger import FOCUS
from akasha_model.ledger import WIDTH as BASE_WIDTH
from akasha_model.pattern_risk import PatternFields, PatternRisk
from akasha_model.stride import MODES, WIDTH, MassRisk, choose
from akasha_model.stride import inputs as design

CONTROLS = ("specialized", "evidence", "adaptive")
ARMS = ("v0", *CONTROLS, *MODES)
TAGS = {k: ("pattern_" if k in CONTROLS else "mass_") + k for k in ARMS[1:]}
PAIRS = (
    *((k, "v0") for k in ARMS[1:]),
    *((k, b) for k in MODES for b in CONTROLS),
    *((k, "linked") for k in MODES[1:]),
    ("mixture", "targeted"),
)


def load_policy(seed):
    return json.loads((ROOT / f"policy-{seed}.json").read_text(encoding="utf8"))


def policy(config, baseline):
    if not config.get("mass_blend"):
        return base_policy(config, baseline)
    model = MassRisk(np.asarray(config["field"]), np.asarray(config["joint"]))
    return model, config["threshold"], PatternFields(model, config["partial"]["cutoff"])


def trainer(seed, rows, ds):
    held = torch.load(ROOT / f"fit-{seed}.pt", weights_only=True, map_location="cpu")["held"]
    old = base_trainer(seed, rows, ds)
    y, d = labels(rows, ds)

    def fit(seed, k, proxy, data, measure, baseline):
        if k in CONTROLS:
            return old(seed, k, proxy, data, measure, baseline)
        out = held[k].numpy()
        model = PatternRisk.fit((*calibration_inputs(out), d, out[:, :5] == y), data[0])
        measure(k, "base_" + k, data, model, PatternFields(model))
        combined = MassRisk(model.field, model.joint)
        _, state = measure(k, TAGS[k], data, combined, PatternFields(combined))
        return dict(state, mass_blend=True)

    return fit


class Prepare:
    def __init__(self, svc, weights):
        self.big = svc.preparers["specialized"].big
        self.weights = weights
        self.page = torch.empty(1, WIDTH, pin_memory=True)
        self.gpu = self.page.cuda()

    def __call__(self, svc, k, row, b, live):
        t = row["workflow"]
        if t in FOCUS:
            ranker = self.big.old.selector.editions
            if row.get("locale"):
                selected, base = self.big.language(row, ranker)
            else:
                selected = self.big.old.dialogue.filter(row, ranker)
                base = facts(selected)
            x = design(t, selected["context"], base)
            k = "linked"
        else:
            x = design(t, row["context"])
            state = self.weights[t]
            if k == "early":
                k = choose(x, state["router"].numpy())
            if k != "linked" and state[k] == 0:
                k = "linked"
        self.page[0].numpy()[:] = x
        payload = {"x": self.gpu.copy_(self.page, non_blocking=True)}
        if k != "linked":
            _, meta = self.big(svc, "native_large", row, b, live)
            payload.update(meta)
        return k, payload


def graph(k, t, opts, matrix, alpha, small, big, old):
    def forward(b):
        x = b["x"]
        logits = x @ matrix
        if k != "linked":
            ids = b["grams"]
            if k == "targeted":
                add = (
                    big(t, ids, opts, b["meta"], 3)
                    if t == TRACE
                    else small.model.decide(small.index[t], ids, opts, small.bias[t])
                )
            else:
                head, gate = old
                context = x[:, :BASE_WIDTH]
                compact = small.model.decide(small.index[t], ids, opts, small.bias[t])
                zero, three = big.alternatives(t, ids, opts, b["meta"], (0, 3))
                add = pool("adaptive", context, context @ head, compact, zero, three, gate)
            logits = logits + alpha * add
        return pack(logits, opts)

    return forward


def build(seed, ds, samples, train):
    svc = previous(seed, ds, samples, train)
    state = torch.load(ROOT / f"fit-{seed}.pt", weights_only=True, map_location="cpu")
    assert state["tasks"] == list(ds)
    weights = state["weights"]
    prep = Prepare(svc, weights)
    svc.experiment.arms = svc.experiment.base = ARMS
    svc.preparers = {**{k: svc.preparers[k] for k in CONTROLS}, **dict.fromkeys(MODES, prep)}
    old = torch.load(PARENT / f"fit-{seed}.pt", weights_only=True, map_location="cuda")["weights"]
    small = Candidate(seed, "small_map", ds)
    big = candidate(seed, "large", ds)
    for t, w in weights.items():
        sample = next(b["native"] for row, _, b in samples if row["workflow"] == t)
        matrix = w["matrix"].cuda()
        for k in MODES[:-1]:
            payload = dict(x=torch.zeros_like(prep.gpu))
            if k != "linked":
                if not w.get(k):
                    continue
                payload.update(grams=sample["grams"], meta=torch.zeros_like(prep.big.buffers[t]))
            fn = graph(k, t, ds[t].options, matrix, w.get(k), small, big, old.get(t))
            svc.calls[t, k] = fn, Replay(fn, payload)
    return svc


@torch.no_grad()
def main(folder, frozen):
    parts, ds, items = inputs(folder)
    paired = {k: [] for k in ARMS}
    for seed in SEEDS:
        svc = build(seed, ds, items["test"], parts["train"])
        if frozen:
            replay(seed, svc, items, parts, load_policy(seed), restore_policy=policy)
        else:
            state = qualify(
                seed,
                svc,
                items,
                parts,
                paired,
                cascade=False,
                extra_policy=trainer(seed, parts["train"], ds),
                large_arms=("specialized", "adaptive", "targeted", "mixture"),
            )
            (ROOT / f"policy-{seed}.json").write_text(json.dumps(state), encoding="utf8")
        del svc
    if not frozen:
        paired_intervals(paired, PAIRS, ds, parts["test"])


if __name__ == "__main__":
    if "--report" in sys.argv:
        rows = [records(ROOT / f"{stem}.txt") for stem in ("official", "replay", "repeat")]
        print(json.dumps(report(*rows, arms=ARMS, tags=TAGS), indent=2))
    else:
        main(Path(sys.argv[1]), "--replay" in sys.argv[2:])
