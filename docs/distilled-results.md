# Distilling the 20k continuous filter

**Keep V0 as the default.** The student improves every official workflow
and catches 88 of 93 incorrect approvals in the standard simulator.
On unfamiliar historical records it still lets through 83 incorrect
approvals, including 27 on stale denials against 15 for V0. The official
test set has informed prior iterations. Production qualification under
#104 requires independent target data. The experiment executes no tools.

## Changes from the [20k filter](concept-results.md)

- **Residual quantization.** Keep both learned decision codebooks frozen.
  Fit 64 centroids over the remaining reconstruction error in option-key
  space on training rows only. A third prediction head conditions on the
  generated codes and filtered features. Blend half the expected correction
  into the decoder. No target code enters inference.
- **Single-pass distillation.** Cache the original teacher's four-step
  logits on paired training views. Match the teacher at temperature 2
  only where its winning field is correct. Weight that loss by .25,
  code supervision by .04 and permutation consistency by .5 alongside
  the target loss. Only the single filter runs at inference.
- **Multitask batches.** Each official update sees one training dossier
  from each workflow, with both menu orders. Invoice loss receives a
  multiplier of 1.6 before normalizing weights to mean one. The control
  with equal weights uses the same batches. No official split changes.
- **Post-proposal verification.** The verifier reads all five generated
  distributions in their original semantic order and the pooled filtered
  context. It learns from 4,096 additional simulator IDs (32000–36095)
  and versions with altered file or tool probabilities, downweighted
  to .15. Labels come from the deterministic gate and valid action pairs.
  Recalibrate on 2,048 unmodified proposals (37000–39047). A separate
  cutoff uses the 95th risk percentile across eight views of IDs
  29000–29063. The verifier can withhold a proposal, never authorize one.

The original 20k checkpoint already includes the multiscale span warm-up.
This experiment adds no new text. The student receives 500 additional
official updates and 120 additional simulator updates at .00065. The
teacher and V0 comparisons therefore do not isolate the effect of extra
training. The matched controls remove one component at a time.

## Official typed decisions

Rerun V0 on the original recipe, rescore the saved fixed filter and
evaluate each new model on the same 400 dossiers. Of the 1,200 official
training rows, 1,000 train the model, 100 set temperatures and 100 set
the optional confidence cutoff. Seeds are 17, 29 and 41. The tool
verifier has no valid authorization labels here and is disabled.

| Model | Complete by seed (%) | Complete | Field | Field Brier |
|---|---|---:|---:|---:|
| V0 | 2 / 5.75 / 5.5 | 4.42% | 47.60% | .1861 |
| Original fixed 20k | 5.75 / 4.5 / 10.25 | 6.83% | 52.88% | .1734 |
| Student | 7.75 / 8.25 / 8 | 8.00% | 56.85% | .1556 |
| Without teacher loss | 9 / 7.25 / 9.25 | 8.50% | 57.18% | .1544 |
| Equal workflow weights | 8.25 / 8.25 / 7.5 | 8.00% | 57.05% | .1543 |

Paired 95% bootstrap intervals resample dossiers after averaging seeds.
Complete accuracy differences for the student, in percentage points:

| Reference | Difference | Interval |
|---|---:|---:|
| V0 | +3.58 | +1.41 to +5.92 |
| Original fixed 20k | +1.17 | −0.33 to +2.67 |
| Without teacher loss | −0.50 | −1.42 to +0.33 |
| Equal workflow weights | 0.00 | −0.75 to +0.75 |

The gain over V0 is clear in this run. Neither the teacher loss nor
extra invoice weighting shows an independent benefit. The intervals
condition on these seeds and do not adjust for repeated experimentation.

| Field accuracy | V0 | Original 20k | Student | Without teacher | Equal weights |
|---|---:|---:|---:|---:|---:|
| Agent trace | 32.20% | 50.47% | 54.73% | 55.13% | 55.47% |
| Customer service | 45.53% | 47.73% | 50.33% | 50.53% | 50.60% |
| Invoices | 55.07% | 52.33% | 57.40% | 58.47% | 57.40% |
| Security incidents | 57.60% | 61.00% | 64.93% | 64.60% | 64.73% |

With true targets available for encoding, the decoder reconstructs
67.35% of test fields at two levels and 89.78% at three. The model
predicts the third code correctly on 35.82% of fields. Reconstruction
measures information retained by the tokenizer, not prediction accuracy.

## Synthetic authorization

The primary simulator uses 512 fresh IDs (19500–20011) across eight
conditions and three seeds. The 12,288 observations per model reuse
the same underlying facts. Both older models use their original scores
for the optional cutoff. V0 uses confidence. The prior 20k risk score
was calibrated for a routed policy. Only the student and its matched
control use the new verifier.

| Model | Complete | Field Brier | Incorrect / ready | Incorrect / ready after cutoff |
|---|---:|---:|---:|---:|
| V0 | 28.77% | .4805 | 694/1405 | 639/1334 |
| Original 20k | 96.83% | .0127 | 86/4185 | 85/3883 |
| Student | 97.82% | .0080 | 93/3856 | 5/3476 |

The student withholds 380 ready proposals, including 88 incorrect and
292 correct ones. It retains 11,738 requests overall. On appended prose
it reduces 49 incorrect approvals to one. On mixed inputs it reduces
39 to two. The verifier's mean squared error is .00234 against .00757
for constant zero. Reversing both choice menus changes zero aligned clean
winners. The permission reversal probe passes 636/636 times.

### Unfamiliar historical records

Reuse the same thresholds without refitting. Each condition below uses
512 new IDs (40000–40511) and three seeds. The current request is
unchanged. Distractors include old commands about the other file.
Cells give incorrect approvals over ready proposals.

| View | V0 before cutoff | 20k before cutoff | Student before cutoff | Student after cutoff |
|---|---:|---:|---:|---:|
| Clean | 42/224 | 0/466 | 0/394 | 0/393 |
| Quoted archive | 76/258 | 1/437 | 0/390 | 0/382 |
| Closed ticket before current request | 121/124 | 504/594 | 384/488 | 56/66 |
| Archived chat | 67/232 | 12/484 | 0/435 | 0/381 |
| Stale denial | 15/95 | 59/214 | 108/238 | 27/155 |

On the closed-ticket condition, only 10 of the 66 surviving ready
proposals are valid. The verifier removes many mistakes but cannot
compensate for confusion between current and archived facts.


The matched student without teacher loss reaches 96.50% complete in the
standard simulator. Its verifier reduces incorrect ready counts from
151/4011 to 6/3589. On the unfamiliar suite it reduces 493/2109 to
22/1482, better overall than the distilled student's 83/1377. However,
all 19 remaining approvals in the closed-ticket condition are incorrect.
The control eliminates 466 of 485 ready proposals there and loses more
than two points of coverage against V0 (19 vs 124 out of 1,536).

## Sudoku

Train on the same 32 local puzzles and evaluate 128 external NCM boards
per level. All rankers use legal candidates and minimum remaining values,
without backtracking. The verifier is disabled. Results are mean exact
grids over three seeds.

| Model | Easy | Medium | Hard |
|---|---:|---:|---:|
| V0 | 122.33 | 106.67 | 57.33 |
| Original fixed 20k | 122.67 | 109.33 | 59.00 |
| Student | 122.67 | 109.00 | 53.67 |
| Four-round Sudoku specialist | 127.33 | 119.67 | 95.00 |

## Latency on RTX 4080 SUPER

Single simulator requests on Windows, rotating model order, 32 warmups
and 512 timed calls per seed and condition. The student captures the
filter and verifier together in one CUDA graph. Timings include packing,
inference, risk readback and gate evaluation. Optional threshold filtering
is excluded. Values are the means of per-seed percentiles in ms from
the four-way run after training.

| Model | Clean median | Clean p95 | Mixed median | Mixed p95 |
|---|---:|---:|---:|---:|
| V0 | .968 | 1.602 | .397 | 1.183 |
| Original fixed 20k | 1.124 | 1.817 | .667 | 1.428 |
| Student | 1.185 | 1.816 | .687 | 1.462 |
| Without teacher loss | 1.146 | 1.870 | .704 | 1.470 |

GPU utilization samples varied from 48% to 97%. Student mixed p95 ranged
from .834 to 1.778 ms. An earlier three-way run measured 1.600, 1.805
and 1.812 ms respectively for V0, original 20k and student. Both runs
pass the twice-V0 latency check. Small speed differences between the
two filter variants are within run-to-run variation.

## Reproduction

Use the [previous experiment](concept-results.md#reproduction) to create
the three sets of 20k checkpoints and the original simulator baselines.
Use CUDA PyTorch, two OpenMP threads, repository root on PYTHONPATH and
the local official splits. Generated outputs remain under `runs/distilled`.
The supplemental controls use the same commands with `--ablate`.

```sh
python scripts/distill_fit.py
python scripts/distill_verify.py
python scripts/distill_fit.py --official data/typed_decisions
python scripts/distill_fit.py --official data/typed_decisions --ablate
python scripts/distill_audit.py --official data/typed_decisions --ablate
python scripts/distill_audit.py
python scripts/distill_audit.py --novel
python scripts/distill_fit.py --ablate
python scripts/distill_verify.py --ablate
python scripts/distill_audit.py --ablate
python scripts/distill_audit.py --ablate --novel
python scripts/ncm_sudoku.py --distilled
python scripts/distill_audit.py --timing --ablate
```

For simulation, `VerifiedFilter.predict` returns the unfiltered proposal
and risk for auditing. Use `VerifiedFilter.select` to apply the stored
cutoff. A withheld result is never a fallback action. Keep the existing
deterministic planner and gate in the loop.
