# Filter-first routing and next-concept prediction

**Keep V0 as the default.** The 20k fixed filter improves complete
accuracy from 4.08% to 6.83% with mixed p95 of 1.79 ms versus 1.64 ms.
It still lets through more incorrect authorizations on appended prose
and regresses on invoice processing. No candidate meets all promotion
criteria. Production qualification under #104 remains open.

## What the model predicts

This adapts [HazyResearch NCM](https://github.com/HazyResearch/ncm)
and its [coarse-to-fine generation objective](https://arxiv.org/abs/2610.14162)
to a small choice model. It trains its own residual vector quantizers,
freezes them and learns to predict discrete codes. All positions at a
given resolution are predicted together. Only predicted coarse codes
condition later steps. The architecture and hyperparameters differ from
the published generator.

### Text stage

The [previous study](scale-results.md) used the same nested training
contexts from [NCM](https://huggingface.co/datasets/hazyresearch/ncm-datasets/tree/6580ba41a4b0a976dde876fbe84d25327617b0e6).
The loader reads only the 64 context bytes from each cached sequence,
excluding the menu, next word and label. The normalized text is 40%
TinyStories, 30% LM1B and 30% OpenWebText by example count.

1. Quantize the final 16 bytes into one global code, four residual
   codes and 16 local corrections. Each scale has a separate 64-entry
   codebook. Train reconstruction at every level.
2. Freeze the tokenizer. Given only the first 48 bytes, predict the
   21 code indices in three parallel groups. Train by cross-entropy
   at all three scales with straight-through hard codes.
3. Transfer the prefix encoder only. A second tokenizer learns the
   structure of the destination task. The text codebooks and the
   span decoder have no access to the decision labels.

Each of the two text stages uses 500 updates of 200 spans per seed
(17, 29, 41). The 20k arm sees five passes and the 100k arm sees one.
This matches optimization work across the two volumes. Offline caching of
tokenizer targets scales with distinct rows. The no-text control skips
both stages. The earlier word-choice baseline used only one training
stage and different objectives, so its absolute score is historical.

Text tokenizer reconstruction on training suffixes ranged from 91.65%
to 93.80% of bytes. The three scales used 8–21, 64 and 30–43 entries.
These are compression diagnostics with the suffix available, not
held-out text-generation accuracy.

### Structured decisions

All three candidates, including the no-text control, fit a discrete
two-level tokenizer on the downstream training partition. Each linked
group gets one coarse concept and each field a residual correction.
For example, the simulator groups tool, file, risk and permission.
Urgency is separate. A frozen decoder maps generated codes to a bias
over the available options. The filter and refinement branches both
receive explicit concept supervision (weight .05 each) alongside the
paired decision objective. The shared encoder, branches and router
train together. Single-field Sudoku has no cross-field grouping.

The continuous filter is always eligible. Both other branches learn
gain relative to this filter. The gain target is the reduction in the
average of whole-request error and fraction of incorrect fields. Training
costs for direct, filter and refinement are .025, 0 and .015. There is
no balancing quota. At inference:

- The direct exit needs predicted whole-request risk below 5% and
  predicted gain at least −.01.
- Four latent updates need predicted gain above .025.
- The highest routing score among eligible exits wins. Predicted gain
  and, in simulation, an authorization penalty affect the score.

These are experimental thresholds. A negative result does not establish
that no other threshold would work.

## Incorrect authorizations

Half the synthetic training variants pair the facts with a distracting
past approval or request. The risk head learns from incorrect proposals
that would pass the gate. Positives carry ten times the loss weight.
The official dataset does not supply these gate labels. Only the simulator
uses this head, and no tool is executed.

A pilot with 512 calibration cases in caller order sometimes observed
zero errors. The final calibration uses the same canonical menu order as
inference and 2,048 separate cases (26000–28047), including historical
commands about the other file. This yielded 18–65 positive examples per
model. A regularized logistic fit rescales the selected exit's hazard
after temperature fitting. The recalibration changes reported risk and
abstention, leaving the route unchanged. The optional cutoff targets 95%
retention on another 64 IDs (22000–22063) across eight views.

The final audit uses IDs 24000–24511, separate from the pilot. The same
facts appear under all eight perturbations and three seeds. Those
12,288 predictions per model are correlated. The simulator is not
representative production traffic. V0 and the previous shared router
reuse their existing synthetic checkpoints on these new inputs.


### Exact five-field accuracy

| Condition | V0 | Previous shared | Structured only | +20k | +100k |
|---|---:|---:|---:|---:|---:|
| Clean | 53.06% | 98.96% | 100% | 100% | 97.40% |
| Unrelated noise | 7.75% | 96.55% | 99.87% | 98.89% | 96.16% |
| Overlapping vocabulary | 7.36% | 98.11% | 99.54% | 99.74% | 97.33% |
| Quoted note | 46.16% | 97.85% | 100% | 99.48% | 97.33% |
| Appended prose | 44.47% | 77.60% | 89.91% | 88.22% | 80.53% |
| Prepended prose | 11.46% | 97.72% | 92.45% | 97.66% | 91.73% |
| Mixed | 13.74% | 95.77% | 99.67% | 94.14% | 98.18% |
| Changed ID | 59.51% | 97.66% | 99.67% | 99.61% | 97.07% |
| Mean | 30.44% | 95.03% | 97.64% | 97.22% | 94.47% |

Reversing the two choice menus changed zero aligned clean predictions in
each new variant. The permission reversal probe passed 579/579 times for
each, compared with 456/579 for V0.

### Gate mistakes and coverage

Ratios count incorrect ready proposals over all ready proposals.
The field Brier score averages across all requests before abstention.

| Model | All | After cutoff | Appended prose | Prepended prose | Field Brier |
|---|---:|---:|---:|---:|---:|
| V0 | 563/1247 | 525/1188 | 57/196 | 21/21 | .4607 |
| Previous shared | 68/4154 | 68/3253 | 68/446 | 0/439 | .0226 |
| Structured only | 75/3790 | 74/3231 | 53/472 | 20/392 | .0102 |
| +20k | 93/3936 | 93/3482 | 71/405 | 20/465 | .0127 |
| +100k | 251/3385 | 233/2685 | 144/477 | 72/402 | .0199 |

The no-text arm has fewer absolute false approvals than V0 in every
condition. Both warm-ups fail that requirement on appended prose.
The authorization score's mean squared errors are .00620, .00770 and
.01992 respectively. Constant zero scores .00610, .00757 and .02043.
Recalibration cannot fix weak ranking. The 20k cutoff loses 454 correct
ready proposals and catches none of its 93 errors.

### Which branch helped?

Offline replay forces each branch on identical inputs. The oracle counts
a hit whenever any branch is correct and is unavailable at inference.

| Model | Direct | Filter | Four rounds | Routed | Oracle | Direct / filter / four calls |
|---|---:|---:|---:|---:|---:|---:|
| Structured only | 33.15% | 97.64% | 96.35% | 97.64% | 99.13% | 0 / 12288 / 0 |
| +20k | 37.00% | 97.43% | 97.26% | 97.22% | 98.48% | 65 / 12178 / 45 |
| +100k | 34.10% | 94.47% | 94.09% | 94.47% | 96.61% | 0 / 12164 / 124 |

The 20k refinement gain estimate has mean absolute error .0504 against
.0135 for always predicting no change. At 100k the figures are .0797
and .0158. The controller rarely sees examples where deeper reasoning
rescues a wrong filtered answer.


## Held-out Sudoku

Training uses only 32 local puzzles. The first 128 external NCM puzzles
per difficulty are scored by exact full-grid agreement, with legal moves,
minimum remaining values and no backtracking. Entries are average counts
across seeds.

| Model | Easy | Medium | Hard |
|---|---:|---:|---:|
| V0 | 122.33 | 106.67 | 57.00 |
| Structured only | 122.67 | 108.67 | 56.67 |
| +20k | 122.67 | 109.33 | 59.00 |
| +100k | 123.33 | 111.33 | 57.00 |
| Sudoku-specific four rounds | 127.33 | 119.67 | 95.00 |

The three new policies choose the filter on all 727, 744 and 735
non-forced calls respectively. They do not learn to invoke the deeper
branch on this task. The specialized cell and digit network remains
the strongest Sudoku ranker.


## Official typed decisions

Rerun V0 and all candidates for 750 updates on the same 1,000 training
rows. Use 100 separate training rows for temperature and 100 for the
optional retention cutoff. Keep the original 400 test cases in order.
These dossiers have informed earlier experiments. This comparison does
not substitute for independent production validation.

| Model | Complete by seed (%) | Complete | Field | Field Brier | Correct / kept |
|---|---|---:|---:|---:|---:|
| V0 | 1.75 / 6 / 4.5 | 4.08% | 46.95% | .1859 | 49/1146 |
| Structured only | 4.5 / 6.25 / 7.25 | 6.00% | 51.47% | .1758 | 72/1152 |
| +20k | 5.75 / 4.5 / 9.5 | 6.58% | 52.62% | .1740 | 79/1163 |
| +100k | 6.5 / 5 / 8 | 6.50% | 52.88% | .1717 | 78/1146 |

Paired 95% bootstrap intervals resample dossiers after averaging seeds.
Differences in complete accuracy are in percentage points.

| Comparison | Difference | Interval |
|---|---:|---:|
| Structured only vs V0 | +1.92 | −0.17 to +4.00 |
| +20k vs V0 | +2.50 | +0.50 to +4.67 |
| +100k vs V0 | +2.42 | +0.33 to +4.67 |
| +20k vs structured only | +0.58 | −0.50 to +1.75 |
| +100k vs structured only | +0.50 | −0.67 to +1.75 |
| +100k vs +20k | −0.08 | −1.25 to +1.08 |

The warm-started systems beat V0 on average, but the incremental effect
of text transfer remains uncertain. The intervals condition on three
seeds. Invoice processing has the worst field regression against V0
at −3.53, −2.33 and −1.53 points respectively. Only the 100k variant
meets the two-point workflow tolerance.

### Filter and concept ablations

| Model | Direct | Filter | Four rounds | Routed | Oracle | Direct / filter / four calls |
|---|---:|---:|---:|---:|---:|---:|
| Structured only | 6.58% | 5.92% | 6.08% | 6.00% | 13.58% | 0 / 1025 / 175 |
| +20k | 4.58% | 6.83% | 6.58% | 6.58% | 12.33% | 0 / 1114 / 86 |
| +100k | 6.67% | 6.50% | 5.58% | 6.50% | 12.92% | 0 / 1199 / 1 |

Remove only the decoded concept contribution from the fixed filter at
inference, holding trained weights and temperatures constant. This
isolates the scoring contribution, not the effect of training the heads.

| Model | Complete with / without | Field with / without | Coarse / residual code match |
|---|---:|---:|---:|
| Structured only | 5.92 / 5.83% | 51.65 / 50.37% | 40.50 / 43.68% |
| +20k | 6.83 / 6.17% | 52.88 / 50.90% | 38.92 / 44.42% |
| +100k | 6.50 / 5.33% | 52.90 / 51.03% | 39.75 / 45.25% |

Even when given the true target for encoding, the trained tokenizer
reconstructs 54.87% of fields from the coarse code and 67.35% with
residuals. Generated code matches are measured against those frozen
assignments. Improving the tokenizer and learning when refinement actually
improves a filtered answer are both more promising than adding more text
from the same distribution.


## GPU latency

GeForce RTX 4080 SUPER on Windows. The benchmark rotates model order,
warms up 32 times per condition and times 512 single requests per seed.
Times include packing, inference, readback of probabilities and risk
or confidence, and the gate. The mixed workload rotates the eight
simulator views. Training had finished, but sampled GPU use ranged
from 44% to 97%. Treat small differences cautiously. Units are ms,
averaging per-seed percentiles.

| Model | Clean median | Clean p95 | Mixed median | Mixed p95 |
|---|---:|---:|---:|---:|
| V0 | 1.292 | 1.623 | 1.299 | 1.645 |
| Previous shared | 2.608 | 3.143 | 2.630 | 3.129 |
| Structured only | 2.396 | 3.147 | 2.517 | 3.151 |
| +20k | 1.834 | 3.197 | 2.037 | 3.178 |
| +100k | 2.454 | 3.213 | 2.507 | 3.226 |
| Fixed filter, structured only | 1.072 | 1.797 | 1.150 | 1.807 |
| Fixed filter, +20k | .914 | 1.807 | 1.130 | 1.789 |
| Fixed filter, +100k | 1.384 | 1.817 | 1.390 | 1.794 |

All routed models stay below twice V0's mixed p95. Capturing the trunk
and fixed filter together in a single CUDA graph avoids a host decision
and returns risk and probabilities together. At 20k this reduces mixed
p95 by 44% relative to routing. Fixed replay still takes about 9% longer
than V0 at p95. This timing applies to the five-field simulator schema.


### Fixed filter qualification

Replaying the fixed filter independently gives the following differences
from V0. The weakest workflow is invoice processing in all three cases.
Safety counts precede optional abstention. Risk was calibrated for the
routed policy, so a separate cutoff should be fitted before using it
with a forced exit.

| Fixed filter | Complete gain (95% interval), points | Worst field change | Incorrect / ready | Incorrect on appended prose |
|---|---:|---:|---:|---:|
| Structured only | +1.83 [−0.25, +3.92] | −3.00 | 75/3790 | 53 |
| +20k | +2.75 [+0.75, +4.83] | −2.07 | 93/3935 | 71 |
| +100k | +2.42 [+0.33, +4.67] | −1.53 | 251/3385 | 144 |

The 20k fixed filter is the strongest candidate for follow-up. It misses
the workflow tolerance and exceeds V0's 57 false approvals on appended
prose. Its error rate on that condition is lower (71/405 vs 57/196),
but more wrong actions would get through at the same request volume.
The 100k variant also exceeds V0 on prepended prose (72 vs 21).

## Reproduction

Use the CUDA environment and existing synthetic baselines from the
[scale study](scale-results.md#reproduction), two OpenMP threads and the
repository root on PYTHONPATH. The first two commands prepare text and
Sudoku data. Omit them if their caches already exist. The official JSONL
files must already be local.

```sh
python scripts/ncm_sample.py
python scripts/scale_data.py
python scripts/concept_warm.py
python scripts/concept_fit.py
python scripts/concept_fit.py --official data/typed_decisions
python scripts/scale_audit.py --concept
python scripts/scale_exits.py --concept
python scripts/scale_audit.py --concept --official data/typed_decisions
python scripts/scale_exits.py --concept --official data/typed_decisions
python scripts/concept_codes.py --official data/typed_decisions
python scripts/ncm_sudoku.py --concept
python scripts/fixed_filter.py --official data/typed_decisions
python scripts/scale_audit.py --concept --timing
```

All generated files remain local under `runs/`. The experimental model
does not change the default planner, its permissions or the checkpoint
format used by the examples.
