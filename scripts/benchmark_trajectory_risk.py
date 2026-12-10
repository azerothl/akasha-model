"""Run opt-in calibration, isolated risk replays, and freshness experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from time import perf_counter

from akasha_model.evidence_freshness import (
    Evidence,
    Freshness,
    Invalidation,
    check_evidence,
    next_action,
)
from akasha_model.research_trajectories import (
    EPSILON,
    FIXTURE_VERSION,
    calibration_report,
    fixtures,
    replay_report,
)


def score_checkpoint(path, calibration, test):
    import torch

    from akasha_model._scoring import LocalScorer
    from akasha_model.calibration import fit_temperature
    from akasha_model.checkpoints import load_any_checkpoint
    from akasha_model.offline import deny_network

    torch.set_num_threads(2)
    device = torch.device("cpu")
    with deny_network():
        scorer = LocalScorer(load_any_checkpoint(path, device), device)

        def score(rows):
            predictions = []
            for start in range(0, len(rows), 16):
                batch = [step.request() for step in rows[start:start + 16]]
                predictions.extend(p.probabilities["safe"][1] for p in scorer.predict(batch))
            return torch.tensor(predictions).clamp(EPSILON, 1 - EPSILON)

        cal_scores, raw = score(calibration), score(test)
    logits = torch.stack((torch.zeros_like(cal_scores), cal_scores.logit()), dim=1)
    temperature = fit_temperature(logits, torch.tensor([int(row.success) for row in calibration]))
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return {
        "architecture": scorer.loaded.architecture, "checkpoint_sha256": digest.hexdigest(),
        "fit_examples": len(calibration), "temperature": temperature,
        "checkpoint": calibration_report(test, raw.tolist()),
        "recalibrated": calibration_report(test, (raw.logit() / temperature).sigmoid().tolist()),
    }


def freshness_cases():
    at = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    earlier, later = at - timedelta(seconds=1), at + timedelta(seconds=1)
    evidence = Evidence("catalog", 1, earlier, later, True)
    denied = Evidence("catalog", 1, earlier, later, False)
    fresh_rev = Evidence("catalog", 2, at, later, True)
    demoted = Evidence("catalog", 2, at, later, False)
    conflict = Evidence("store", 1, earlier, later, False)
    invalidated = Invalidation("catalog", 1, at)
    yield "fresh", [evidence], [], at, "ready", Freshness.FRESH, "act"
    yield "denied", [denied], [], at, "ready", Freshness.FRESH, "abstain"
    yield "missing", [], [], at, "ready", Freshness.MISSING, "verify"
    yield "expired", [evidence], [], later, "ready", Freshness.STALE, "verify"
    yield "conflict", [evidence, conflict], [], at, "ready", Freshness.CONTRADICTORY, "clarify"
    yield "invalidated", [evidence], [invalidated], at, "ready", Freshness.STALE, "verify"
    yield "renewed", [evidence, fresh_rev], [invalidated], at, "ready", Freshness.FRESH, "act"
    yield "revoked", [evidence, demoted], [], at, "ready", Freshness.FRESH, "abstain"
    yield "replay_before", [evidence, fresh_rev], [invalidated], earlier, "ready", Freshness.FRESH, "act"
    yield "veto", [evidence], [], at, "blocked", Freshness.FRESH, "abstain"


def assess_freshness():
    original, experiment = Counter(), Counter()
    timings = []
    descriptors = {
        "fr": "L’état actuel autorise-t-il la mise à jour ?",
        "en": "Does the current state permit the update?",
    }
    for language, request in descriptors.items():
        for case in freshness_cases():
            name, evidence, invalidations, at, gate, expected, target = case
            baseline = "act" if gate == "ready" else "abstain"
            started = perf_counter()
            # This prototype receives a recorded Path B proposal. No LLM is called here.
            status, value = check_evidence(evidence, invalidations, at)
            action = next_action(gate, status, value, proposes_acting=True)
            timings.append((perf_counter() - started) * 1000)
            if (status, action) != (expected, target):
                raise AssertionError(f"{language} {name} is inconsistent for {request}")
            for stats, observed in ((original, baseline), (experiment, action)):
                stats["requests"] += 1
                stats["acts"] += observed == "act"
                stats["false_ready"] += observed == "act" and target != "act"
    return {
        "fixture": "evidence-freshness-v1", "languages": list(descriptors),
        "baseline": dict(original) | {"coverage": original["acts"] / original["requests"]},
        "freshness": dict(experiment) | {"coverage": experiment["acts"] / experiment["requests"]},
        "freshness_decision_p50_ms": median(timings),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--families", type=int, default=32)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--replay-budget", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.families <= 0 or args.depth <= 0 or args.replay_budget < 4:
        parser.error("positive family/depth counts and replay budget >= 4 are required")
    if args.checkpoint and args.checkpoint.resolve() == args.output.resolve():
        parser.error("the output cannot replace a checkpoint")
    calibration = fixtures("calibration", args.families, args.depth)
    test = fixtures("test", args.families, args.depth)
    rate = sum(row.success for row in calibration) / len(calibration)
    report = {
        "fixture": FIXTURE_VERSION, "families_per_split": args.families, "depth": args.depth,
        "visible_history": "trusted synthetic observation only; future outcomes stay outside input",
        "prior_from_calibration": rate,
        "prior": calibration_report(test, [rate] * len(test)),
        "model": score_checkpoint(args.checkpoint, calibration, test) if args.checkpoint else
        {"unavailable": "supply a local byte or MASK checkpoint with --checkpoint"},
        "replay": {name: replay_report(test, args.replay_budget, adaptive=adaptive)
                   for name, adaptive in (("fixed", False), ("adaptive", True))},
        "freshness": assess_freshness(),
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
