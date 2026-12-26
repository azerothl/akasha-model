"""Frozen GPU benchmark of conditional trajectories, provenance and error types."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from branch_official import Branch, Variant
from flow_fit import KINDS, ROOT, Candidate
from jointcast_fit import Candidate as Parent
from jointcast_report import compare, records
from relay_official import inputs, replay, service
from repair_official import qualify
from stream_official import paired_intervals

from akasha_model.editions import EditionRanker
from akasha_model.workflow_risk import WorkflowFields, WorkflowRisk

RANKED = {"t_rank": "t_mem", "j_rank": "j_mem"}
ARMS = ("v0", "plain", "fix", "time", "joint", *KINDS, *RANKED)
PAIRS = (
    *((k, "v0") for k in ARMS if k != "v0"),
    *((k, "fix") for k in (*KINDS, *RANKED)),
    *((k, "time" if k[0] == "t" else "joint") for k in (*KINDS, *RANKED)),
    *(
        (f"{p}_{a}", f"{p}_{b}")
        for p in ("t", "j")
        for a, b in (("flow", "more"), ("mem", "flow"), ("rank", "mem"))
    ),
)


BRIDGE = {"fix_t": "t_mem", "fix_j": "j_mem"}
BRIDGE_ARMS = ("v0", "fix", "time", "joint", *BRIDGE)
BRIDGE_PAIRS = tuple((k, b) for k in BRIDGE for b in ("v0", "fix", "time", "joint"))


def bridge_service(seed, ds, samples):
    # Keep the large encoder, prior, differential correction and readout intact.
    reference = Branch().students(seed, ds)["candidates"]["fix"]
    candidates = {k: Parent(seed, k, ds) for k in ("time", "joint")}
    for name, kind in BRIDGE.items():
        decoder = Candidate(seed, kind, ds).model
        candidates[name] = Variant(reference.base, decoder, reference.specialist)
    return service(seed, ds, samples, base=BRIDGE_ARMS, arms=BRIDGE_ARMS, candidates=candidates)


def build(seed, ds, samples, ranker):
    candidates = {k: Candidate(seed, k, ds) for k in KINDS}
    candidates.update({k: Parent(seed, k, ds) for k in ("time", "joint")})
    candidates.update({k: candidates[v] for k, v in RANKED.items()})
    svc = service(seed, ds, samples, base=ARMS, arms=ARMS, candidates=candidates)
    svc.preprocessors = dict.fromkeys(RANKED, ranker.filter)
    return svc


def profile(seed, name, train, data, measure, baseline):
    # Evaluate the alternative for every native checkpoint. Only the two
    # predeclared ranked arms use it on the timed replay.
    model = WorkflowRisk.fit(train, data[0])
    _, state = measure(name, "profile_" + name, data, model, WorkflowFields(model))
    test = data[-1]
    _, q = model.probabilities(*test[:3])
    errors = (~test[3]).sum(1).clip(max=2)
    truth = np.eye(3)[errors]
    print(
        json.dumps(
            dict(
                seed=seed,
                profile=name,
                counts=truth.sum(0).tolist(),
                brier=np.mean((truth - q) ** 2, axis=0).tolist(),
            )
        ),
        flush=True,
    )
    if name not in RANKED:
        return baseline
    state["profile"] = True
    return state


def policy(config, baseline):
    if not config.get("profile"):
        return baseline
    model = WorkflowRisk(np.asarray(config["field"]), np.asarray(config["joint"]))
    return model, config["threshold"], WorkflowFields(model, config["partial"]["cutoff"])


def load_ranker(seed, directory=ROOT):
    state = json.loads((directory / f"policy-{seed}.json").read_text(encoding="utf8"))
    ranker = state["ranker"]
    return EditionRanker(np.array(ranker["weights"]), ranker["keys"]), state


@torch.no_grad()
def main(folder, frozen, *, bridge=False):
    parts, ds, items = inputs(folder)
    directory = ROOT / "bridge" if bridge else ROOT
    directory.mkdir(parents=True, exist_ok=True)
    paired = {k: [] for k in (BRIDGE_ARMS if bridge else ARMS)}
    for seed in SEEDS:
        if frozen:
            ranker, state = load_ranker(seed, directory)
        else:
            ranker = EditionRanker.fit(parts["train"])
        svc = (
            bridge_service(seed, ds, items["test"])
            if bridge
            else build(seed, ds, items["test"], ranker)
        )
        if frozen:
            replay(seed, svc, items, parts, state, restore_policy=policy)
        else:
            state = qualify(
                seed,
                svc,
                items,
                parts,
                paired,
                cascade=False,
                extra_policy=profile,
                large_arms=("fix", *BRIDGE),
            )
            state["ranker"] = dict(asdict(ranker), weights=ranker.weights.tolist())
            (directory / f"policy-{seed}.json").write_text(json.dumps(state), encoding="utf8")
        del svc
    if not frozen:
        paired_intervals(paired, BRIDGE_PAIRS if bridge else PAIRS, ds, parts["test"])


if __name__ == "__main__":
    bridge = "--bridge" in sys.argv
    if "--report" in sys.argv:
        directory = ROOT / "bridge" if bridge else ROOT
        rows = [records(directory / f"{stem}.txt") for stem in ("official", "replay", "repeat")]
        print(json.dumps(compare(*rows, tags={k: "profile_" + k for k in RANKED}), indent=2))
    else:
        main(Path(sys.argv[1]), "--replay" in sys.argv[2:], bridge=bridge)
