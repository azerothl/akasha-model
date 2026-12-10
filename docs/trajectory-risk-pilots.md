# Trajectory calibration, replay risk and evidence freshness

These offline experiments leave the production scorer, gate and thresholds
untouched. They generate synthetic input and invoke no application tools.

```sh
python scripts/benchmark_trajectory_risk.py --families 32 --depth 8 \
  --checkpoint /path/to/typed-tiny-mask.pt --replay-budget 16 \
  --output runs/trajectory-risk.json
```

The optional checkpoint is one supported by the existing local typed scorer.
The command also works without a checkpoint and marks that comparison
unavailable. The output path must be new.

## Calibration by trajectory stage

The versioned generator records past observations, a proposed action and its
simulated outcome. A fixed seed per split assigns complete trajectories to
calibration or test. The next outcome is drawn independently of replay draws.
Only the prefix preceding the proposed action reaches the checkpoint. A
placeholder Noul label satisfies the existing collator. The true label is
retained by the evaluator.

A single temperature is fitted on calibration scores using the existing
`fit_temperature` routine. The test report compares the raw checkpoint, the
recalibrated checkpoint and the prevalence estimated on calibration. It
provides NLL, Brier and ten-bin ECE overall, at each depth and after a previous
observed failure. Coverage counts only proposals allowed by deterministic
Path A. Coverage-risk reports 0.5, 0.7 and 0.9 as fixed illustrative cutoffs.
Steps within a trajectory are correlated. The existing group error bound
counts a whole accepted trajectory as one error if any accepted step fails.

One CPU run used 32 trajectories per split, 8 steps per trajectory and a
Tiny MASK gate checkpoint (`gate-pilot-mask-7.pt`). The 256 test steps from the held-out trajectories include 168 after a previous failure.

| Predictor | Test Brier | Test NLL | Test ECE | Brier after failure |
| --- | ---: | ---: | ---: | ---: |
| Calibration prevalence | 0.2500 | 0.6931 | 0.0078 | 0.2493 |
| Tiny MASK | 0.2523 | 0.6978 | 0.0483 | 0.2541 |
| Tiny MASK recalibrated | 0.2500 | 0.6932 | 0.0101 | 0.2501 |

The fitted temperature of 17.65 pushes these probabilities toward 0.5.
Recalibration improved aggregate metrics over raw scores while offering no
clear advantage over prevalence. The toy observation model establishes the
evaluation mechanism. It does not measure real workflow outcomes.

## Simulated replay risk

Each allowed step can be replayed against a toy environment with a seeded RNG
independent of the label. The effect score measures dispersion of Boolean
outcomes. The summary score measures disagreement between noisy Boolean
descriptions of those outcomes. The fixed budget uses 16 draws. The adaptive
budget can stop after four unanimous effect and summary draws. Blocked
proposals consume zero draws. The report includes total samples and
wall-clock p50 and p95, AUROC, average precision, Brier and coverage-risk.
It also reports metrics restricted to Path A-ready inputs so that the
deterministic veto cannot account for the entire measured ranking quality.

In the same test, adaptive replay used 3,516 draws versus 3,744 fixed draws.
Full-cohort AUROC was 0.660 versus 0.661 for effects and 0.691 versus 0.692
for summaries. Among Path A-ready inputs, the corresponding fixed and adaptive
AUROCs were 0.591 and 0.592 for effects, and 0.628 and 0.629 for summaries.
The raw dispersion is used as a risk score. Brier is a
diagnostic on that raw scale; no calibrated probability guarantee follows
from the ranking or from these synthetic results. Recorded elapsed time
measures Python simulation overhead on the workstation.

## Versioned evidence freshness

The optional v1 observation format contains `schema_version: 1`, a `source`,
a positive integer `version`, timezone-aware ISO timestamps `observed_at`
and `valid_until`, and the prerequisite Boolean `value`. A trusted
invalidation event contains `source`, `through_version` and `observed_at`.
Evaluate with a trusted clock. Events after that instant are excluded on
replay. A newer observation supersedes previous versions from its source.
Expired evidence or a version covered by an invalidation cannot authorize
acting. Conflicting eligible values require clarification; missing or stale
evidence requests verification. A fresh negative value or a recorded Path A
block prevents acting. Only a fresh positive value plus Path A readiness
allows a Path B proposal to act.

This experiment assumes the input sources are trusted alternatives for one
prerequisite. It does not turn user-provided claims into trusted evidence.
Hosts remain responsible for source authorization, handling all prerequisites,
and revalidating evidence at dispatch. Legacy requests keep their existing
contracts and route through the unchanged production gate.

The paired FR/EN fixtures exercise the structured, language-independent
decision, including expiry at the boundary, conflict, invalidation, recovery,
revocation and replay. Across 20 synthetic requests, an always-act Path B
proposal respecting just the recorded gate gives 12 false-ready decisions
with 90% coverage. The prototype gives zero false-ready decisions and 30%
coverage. Median freshness-decision overhead was about 0.003 ms on the
test workstation. These cases measure the protocol and its trade-off. They
exclude an LLM-based interpretation of localized evidence.
