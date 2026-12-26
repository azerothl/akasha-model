"""Frozen GPU comparison of historical fallback policies and complete fold-trained relays."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from bridge_data import ROOT
from bridge_folds import Native
from coadapt_official import policy as original_policy
from coadapt_official import report
from dispatch_fit import pack
from dispatch_official import build as original_build
from dispatch_official import calibrate
from history_fit import segments
from jointcast_report import records
from latent_latency import Replay
from relay_official import inputs, labels, replay
from repair_official import qualify
from stream_official import calibration_inputs, paired_intervals

from akasha_model.bridge import GRAPHS, NEW, WorkflowRisk, select
from akasha_model.dispatch import facts
from akasha_model.history_fusion import pack_trigrams
from akasha_model.pattern_risk import PatternFields

OLD = ("head_small", "head_large")
ARMS = ("v0", *OLD, *NEW)
TAGS = {**{k: "pattern_" + k for k in OLD}, **{k: "workflow_" + k for k in NEW}}
PAIRS = (
    *((k, "v0") for k in ARMS[1:]),
    *((k, b) for k in NEW for b in OLD),
    ("stopped", "learned"),
    ("stopped", "skip"),
    ("native_small", "skip"),
    ("cautious", "learned"),
    ("head_large", "head_small"),
)


def load_policy(seed):
    return json.loads((ROOT / f"policy-{seed}.json").read_text(encoding="utf8"))


def policy(state, baseline):
    if "correction" not in state:
        return original_policy(state, baseline)
    risk = WorkflowRisk(*(np.asarray(state[k]) for k in ("field", "joint", "correction")))
    return risk, state["threshold"], PatternFields(risk, state["partial"]["cutoff"])


def trainer(seed, rows, ds):
    held = torch.load(ROOT / f"held-{seed}.pt", weights_only=True, map_location="cpu")
    old = calibrate(seed, rows, ds)
    y, d = labels(rows, ds)

    def fit(seed, k, proxy, data, measure, baseline):
        if k in OLD:
            return old(seed, k, proxy, data, measure, baseline)
        out = held[k].numpy()
        train = (*calibration_inputs(out), d, out[:, :5] == y)
        model = WorkflowRisk.fit(train, data[0])
        _, state = measure(k, "workflow_" + k, data, model, PatternFields(model))
        return dict(state, correction=model.correction.tolist())

    return fit


class Prepare:
    def __init__(self, seed, previous, widths):
        self.old = previous
        self.raw = False
        self.language = None
        self.weights = {
            k: np.asarray(w)
            for k, w in json.loads((ROOT / f"gain-{seed}.json").read_text(encoding="utf8")).items()
        }
        self.pages = {k: torch.empty(1, w, pin_memory=True) for k, w in widths.items()}
        self.buffers = {k: v.cuda() for k, v in self.pages.items()}

    def __call__(self, svc, name, row, b, live):
        task = row["workflow"]
        if self.language is not None and row.get("locale"):
            selected, x = self.language(row, self.old.selector.editions)
        else:
            selected = self.old.dialogue.filter(row, self.old.selector.editions)
            x = facts(selected)
        page = self.pages[task]
        page[0].numpy()[:] = x
        meta = self.buffers[task].copy_(page, non_blocking=True)
        index = select(task, name, x @ self.weights[task])
        if index == 8:
            return "head", dict(business=meta)
        if live or self.raw or selected is not row:
            pack_trigrams(segments(selected), svc.view)
            grams = svc.ids.copy_(svc.page, non_blocking=True)
        else:
            grams = b["grams"]
        return "fold_" + GRAPHS[index], dict(grams=grams, meta=meta)


def make_graph(net, task, options, h):
    def forward(b):
        return pack(net(task, b["grams"], options, b["meta"], h), options)

    return forward


def build(seed, ds, samples, train):
    svc = original_build(seed, ds, samples, train)
    svc.experiment.arms = svc.experiment.base = ARMS
    state = torch.load(ROOT / f"native-{seed}--1.pt", map_location="cpu", weights_only=True)
    assert state["tasks"] == list(ds) and state["train"].tolist() == list(range(len(train)))
    prep = Prepare(seed, svc.preparers["head_small"], state["widths"])
    svc.preparers = {**{k: prep.old for k in OLD}, **dict.fromkeys(NEW, prep)}
    for j, w in enumerate(state["models"]):
        net = Native(ds, state["widths"], bool(j)).cuda()
        net.load_state_dict(w)
        net.eval().requires_grad_(False)
        for t, d in ds.items():
            sample = next(b["native"] for row, _, b in samples if row["workflow"] == t)
            payload = dict(grams=sample["grams"], meta=torch.zeros_like(prep.buffers[t]))
            for h in range(4):
                fn = make_graph(net, t, d.options, h)
                svc.calls[t, "fold_" + GRAPHS[4 * j + h]] = fn, Replay(fn, payload)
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
                large_arms=("head_large", "native_large"),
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
