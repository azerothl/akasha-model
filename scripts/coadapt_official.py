"""Frozen comparison with both parent checkpoints and the current V0."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from adaptive_official import SEEDS
from branch_official import Branch, Variant
from coadapt_fit import KINDS, ROOT, Candidate
from flow_fit import Candidate as Parent
from flow_official import load_ranker
from flow_official import policy as restore_previous
from flow_official import profile as previous
from jointcast_report import compare, records
from relay_official import inputs, replay, service
from repair_official import qualify
from stream_official import paired_intervals

from akasha_model.editions import EditionRanker
from akasha_model.pattern_risk import ERRORS, PatternFields, PatternRisk
from akasha_model.turns import Provenance, Speaker

ARMS = ("v0", "plain", "fix", "fix_t", "j_rank", *KINDS)
LARGE = ("fix", "fix_t", *(k for k in KINDS if k.startswith("large")))
PAIRS = (
    *((k, "v0") for k in ARMS if k != "v0"),
    *((k, "fix_t" if k in LARGE else "j_rank") for k in KINDS),
    *(
        (f"{prefix}_{a}", f"{prefix}_{b}")
        for prefix in ("large", "small")
        for a, b in (("joint", "head"), ("expert", "joint"))
    ),
)
TAGS = {"j_rank": "profile_j_rank", **{k: "pattern_" + k for k in KINDS}}


def build(seed, ds, samples, ranker, speaker):
    reference = Branch().students(seed, ds)["candidates"]["fix"]
    candidates = {k: Candidate(seed, k, ds) for k in KINDS}
    candidates["fix_t"] = Variant(
        reference.base, Parent(seed, "t_mem", ds).model, reference.specialist
    )
    candidates["j_rank"] = Parent(seed, "j_mem", ds)
    svc = service(seed, ds, samples, base=ARMS, arms=ARMS, candidates=candidates)
    svc.preprocessors = dict.fromkeys(KINDS, Provenance(ranker, speaker).filter)
    svc.preprocessors["j_rank"] = ranker.filter
    return svc


def profile(seed, name, train, data, measure, baseline, *, pattern_arms=KINDS):
    base = previous(seed, name, train, data, measure, baseline)
    model = PatternRisk.fit(train, data[0])
    _, state = measure(name, "pattern_" + name, data, model, PatternFields(model))
    mass, margin, domain, correct = data[-1]
    p = model.distribution(mass, margin, domain)
    for i, mask in enumerate(domain.T.astype(bool)):
        print(
            json.dumps(
                dict(
                    seed=seed,
                    workflow=i,
                    model=name,
                    n=int(mask.sum()),
                    exact=int(correct[mask].all(1).sum()),
                    fields=int(correct[mask].sum()),
                    expected=p[mask, 0].sum(),
                    multiple=int(((~correct[mask]).sum(1) >= 2).sum()),
                    expected_multiple=p[mask][:, ERRORS.sum(1) >= 2].sum(),
                )
            ),
            flush=True,
        )
    return dict(state, pattern=True) if name in pattern_arms else base


def policy(config, baseline):
    if not config.get("pattern"):
        return restore_previous(config, baseline)
    model = PatternRisk(np.asarray(config["field"]), np.asarray(config["joint"]))
    return model, config["threshold"], PatternFields(model, config["partial"]["cutoff"])


def frozen_policy(seed):
    state = json.loads((ROOT / f"policy-{seed}.json").read_text(encoding="utf8"))
    ranker = state["ranker"]
    return (
        EditionRanker(np.array(ranker["weights"]), ranker["keys"]),
        Speaker(np.asarray(state["speaker"])),
        state,
    )


@torch.no_grad()
def main(folder, frozen):
    parts, ds, items = inputs(folder)
    paired = {k: [] for k in ARMS}
    for seed in SEEDS:
        if frozen:
            ranker, speaker, state = frozen_policy(seed)
        else:
            ranker, _ = load_ranker(seed)
            speaker = Speaker(np.load(ROOT / "speaker.npy", allow_pickle=False))
        svc = build(seed, ds, items["test"], ranker, speaker)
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
                large_arms=LARGE,
            )
            state["ranker"] = dict(asdict(ranker), weights=ranker.weights.tolist())
            state["speaker"] = speaker.weights.tolist()
            (ROOT / f"policy-{seed}.json").write_text(json.dumps(state), encoding="utf8")
        del svc
    if not frozen:
        paired_intervals(paired, PAIRS, ds, parts["test"])


def report(official, first, second, *, arms=ARMS, tags=TAGS):
    stats = compare(official, first, second, tags=tags)
    if set(stats) != set(arms):
        raise ValueError("unexpected candidate set")
    expected = sorted(
        (seed, split, n) for seed in SEEDS for split, n in [("noise", 400), ("shift", 96)]
    )
    stress = []
    for run in (first, second):
        rows = [r for r in run if "split" in r]
        if sorted((r["seed"], r["split"], r["n"]) for r in rows) != expected:
            raise ValueError("missing or repeated stress replay")
        stress.append({(r["seed"], r["split"]): r["hits"] for r in rows})
    if stress[0] != stress[1]:
        raise ValueError("inconsistent frozen stress counts")
    for name, result in stats.items():
        by_split = {
            split: sum(hits[name] for (_, view), hits in stress[0].items() if view == split)
            for split in ("noise", "shift")
        }
        result["stress_hits"] = by_split
        result["passes_latency_risk_and_coverage"] = all(
            result[k] for k in ("within_latency", "within_brier", "joint_coverage")
        )
    return stats


if __name__ == "__main__":
    if "--report" in sys.argv:
        rows = [records(ROOT / f"{stem}.txt") for stem in ("official", "replay", "repeat")]
        print(json.dumps(report(*rows), indent=2))
    else:
        main(Path(sys.argv[1]), "--replay" in sys.argv[2:])
