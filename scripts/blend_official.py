"""Frozen dispatch, pooled score controls and live qualification on identical typed cases."""

import json
import sys
from pathlib import Path

import torch
from adaptive_official import SEEDS
from align_fit import Candidate
from blend_fit import ROOT
from bridge_fallback import Localized
from bridge_language import load_language
from bridge_official import build as previous
from bridge_official import policy
from bridge_official import trainer as old_trainer
from bridge_transfer import candidate
from coadapt_official import report
from dispatch_fit import pack
from jointcast_report import records
from latent_latency import Replay
from relay_official import inputs, labels, replay
from repair_official import qualify
from stream_official import calibration_inputs, paired_intervals

from akasha_model.blend import ARMS as NEW
from akasha_model.blend import SECURITY, observations, pool
from akasha_model.ledger import FOCUS, WIDTH
from akasha_model.pattern_risk import PatternFields, PatternRisk

CONTROLS = ("head_small", "native_large")
ARMS = ("v0", *CONTROLS, *NEW)
TAGS = {k: ("workflow_" if k == "native_large" else "pattern_") + k for k in ARMS[1:]}
PAIRS = (
    *((k, "v0") for k in ARMS[1:]),
    *((k, b) for k in NEW for b in CONTROLS),
    ("fixed", "unfed"),
    ("adaptive", "fixed"),
    ("adaptive", "unfed"),
    ("adaptive", "evidence"),
    ("specialized", "evidence"),
    ("fixed", "evidence"),
)


def load_policy(seed):
    return json.loads((ROOT / f"policy-{seed}.json").read_text(encoding="utf8"))


def trainer(seed, rows, ds):
    held = torch.load(ROOT / f"fit-{seed}.pt", weights_only=True, map_location="cpu")["held"]
    old = old_trainer(seed, rows, ds)
    y, d = labels(rows, ds)

    def fit(seed, k, proxy, data, measure, baseline):
        if k in CONTROLS:
            return old(seed, k, proxy, data, measure, baseline)
        out = held[k].numpy()
        model = PatternRisk.fit((*calibration_inputs(out), d, out[:, :5] == y), data[0])
        _, state = measure(k, TAGS[k], data, model, PatternFields(model))
        return dict(state, pattern=True)

    return fit


class Prepare:
    def __init__(self, svc):
        self.big = svc.preparers["native_large"]
        self.big.language = load_language()
        self.compact = Localized(self.big.old, self.big.language)
        self.page = torch.empty(1, WIDTH, pin_memory=True)
        self.gpu = self.page.cuda()

    def __call__(self, svc, name, row, b, live):
        t = row["workflow"]
        if name == "head_small" or (name == "specialized" and t == SECURITY):
            return self.compact(svc, "head_small", row, b, live)
        if name in ("native_large", "specialized") or t in FOCUS:
            return self.big(svc, "native_large", row, b, live)
        self.page[0].numpy()[:] = observations(row["context"])
        features = self.gpu.copy_(self.page, non_blocking=True)
        if name == "evidence":
            return name, dict(features=features)
        _, payload = self.big(svc, "native_large", row, b, live)
        return name, dict(payload, features=features)


def make_graph(name, t, options, old, net, weights):
    head, w = weights

    def forward(b):
        x = b["features"]
        scores = x @ head
        if name != "evidence":
            ids = b["grams"]
            small = old.model.decide(old.index[t], ids, options, old.bias[t])
            if name == "adaptive":
                zero, three = net.alternatives(t, ids, options, b["meta"], (0, 3))
            else:
                zero = net(t, ids, options, b["meta"], 0) if name != "fixed" else None
                three = net(t, ids, options, b["meta"], 3) if name != "unfed" else None
            scores = pool(name, x, scores, small, zero, three, w)
        return pack(scores, options)

    return forward


def build(seed, ds, samples, train):
    svc = previous(seed, ds, samples, train)
    prep = Prepare(svc)
    svc.preparers = dict.fromkeys(ARMS[1:], prep)
    svc.experiment.arms = svc.experiment.base = ARMS
    net = candidate(seed, "large", ds)
    old = Candidate(seed, "small_map", ds)
    state = torch.load(ROOT / f"fit-{seed}.pt", map_location="cuda", weights_only=True)
    for t, weights in state["weights"].items():
        sample = next(b["native"] for row, _, b in samples if row["workflow"] == t)
        for k in NEW[1:]:
            payload = dict(features=torch.zeros_like(prep.gpu))
            if k != "evidence":
                payload.update(grams=sample["grams"], meta=torch.zeros_like(prep.big.buffers[t]))
            fn = make_graph(k, t, ds[t].options, old, net, weights)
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
                large_arms=("native_large", "unfed", "fixed", "adaptive"),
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
