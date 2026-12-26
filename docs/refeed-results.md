# Predicted context feedback, selective distillation and held-out risk

**Keep V0 as the default.** The most accurate native candidate is the 344k
encoder with greedy feedback. It gains 14.83 percentage points of exact
accuracy over V0 and fits within twice V0's mean live p95 on the first
replay. Its advantage over the original native 344k is uncertain. Its
calibrated Brier exceeds the pilot limit and no model, including V0,
qualifies for autonomous five-field decisions at 5% risk.

## Official comparison

Use the [previous checkpoints and splits](foresight-results.md) on an
RTX 4080 SUPER. Keep the 1,000 training dossiers, 100 validation dossiers
for calibration, 100 independent risk dossiers for threshold selection
and 400 official test dossiers. Seeds 17, 29 and 41 repeat the same cases.
Report mean metrics over seeds. Exact requires all five correct answers
before abstention. Field accuracy counts each answer separately.

| Model | Exact % | Field % | Graph p95 ms | Live p50 ms | Live p95 ms | Calibrated Brier | Metadata % | Stress % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.727 | 0.465 | 0.738 | 0.0390 | 4.33 | 0.00 |
| Conditional E5 | **19.67** | **64.72** | 1.248 | 3.530 | 4.060 | 0.1527 | 19.25 | 19.10 |
| E5 with memory | 19.25 | 64.62 | 1.309 | 3.570 | 4.115 | 0.1524 | 18.83 | 9.72 |
| Adaptive E5 | 19.33 | 64.37 | 1.281 | 3.606 | 4.151 | 0.1530 | 19.67 | 19.10 |
| 344k or E5 | 18.83 | 63.80 | 1.370 | 1.085 | 3.787 | 0.1541 | 18.83 | 14.24 |
| Native 344k | 18.50 | 62.50 | 1.364 | 0.952 | 1.322 | 0.1458 | 18.25 | 9.72 |
| Previous full 344k | 18.25 | 62.55 | 1.568 | 1.003 | 1.347 | 0.1434 | 17.83 | 11.11 |
| 344k greedy | **19.08** | 62.57 | 1.663 | 1.032 | 1.377 | 0.1510 | 18.25 | 11.46 |
| 344k learned top 3 | 18.50 | 62.17 | 1.645 | 1.034 | 1.441 | 0.1475 | 18.58 | 11.81 |
| + selective distillation | 18.25 | 62.38 | 1.668 | 1.037 | 1.406 | 0.1467 | 17.83 | 10.42 |
| + transferred risk (guard) | 18.25 | 62.38 | 1.734 | 1.074 | 1.479 | 0.1470 | 17.83 | 10.42 |
| Native compact | 17.83 | 62.57 | 1.265 | 0.861 | 1.167 | 0.1379 | 17.50 | 12.85 |
| Compact single future | 17.50 | 62.43 | 1.340 | 0.881 | 1.243 | 0.1382 | 17.00 | 13.89 |
| Previous full compact | 17.67 | 62.48 | 1.492 | 0.962 | 1.337 | 0.1368 | 17.33 | 11.81 |
| Compact greedy | 17.50 | 62.70 | 1.585 | 0.990 | 1.318 | 0.1373 | 16.75 | 11.81 |
| Compact learned top 3 | 17.50 | 62.68 | 1.559 | 0.990 | 1.367 | 0.1380 | 17.00 | 11.46 |
| + selective distillation and risk (protected) | 17.42 | **62.78** | 1.655 | 1.037 | 1.424 | 0.1374 | 17.17 | 11.46 |

The graph and live columns come from separate passes. Graph timing uses
prepacked inputs, CUDA Graphs, copies, marginals and CPU readback. Live
timing includes semantic encoding, routing, calibration and abstention.
Both exclude application I/O. Use single requests, 32 warmups, rotating
order and a frozen policy for replay. Check eager versus graph outputs,
cached versus live choices and routes, and single versus batch
calibration. The routed control calls E5 on 219 of 1,200 requests.
Native candidates make no online E5 calls. Metadata adds archive
fields. Stress covers 96 variations of 12 authored scenarios. The audit
also scores V0 on both perturbations.

In a second live replay, mean p95 was 0.759 ms for V0, 1.312 for
native 344k, 1.454 for 344k greedy, 1.433 for learned top 3, 1.486
for guard, 1.203 for native compact, 1.242 for compact single future,
1.395 for protected and 4.045 for conditional E5. Stress scores and
abstentions repeated exactly. Greedy remained below twice V0 on all
six seed and replay combinations. Guard crossed that budget on some
runs. Desktop timings vary.

For each dossier, average paired differences across seeds before 10,000
bootstrap resamples within workflows. The exploratory 95% interval for
344k greedy versus V0 is +11.58 to +18.08 points. Versus native 344k the
gain is +0.58 points (−0.50 to +1.67) and versus conditional E5 it is
−0.58 (−2.75 to +1.58). Learned top 3 versus greedy is −0.58 (−1.25 to
+0.08) for 344k and 0.00 (−0.75 to +0.67) for compact. Guard versus native
344k is −0.25 (−1.00 to +0.50). Protected versus native compact is −0.42
(−1.17 to +0.25). Repeated use of the benchmark, multiple comparisons
and selecting the best observed arm limit inference.

## 1. Feed future contexts back into the window

Freeze each encoder and its original one-step predictor. Start with
three observed event pairs. Score possible next pairs against centered
training embeddings at temperature 0.08. Insert the native representation
of the best pair, or the weighted mean of the three most likely pairs,
and drop the oldest observation. Repeat to predict three pairs. Gradients
flow through the weights on the selected codes. Selection itself is
discrete. The mixture follows one trajectory. Future labels enter the
loss only.

A zero-initialized residual output on a 96-unit hidden layer adapts
the prediction at each step. Train it for one pass of 673 updates on
343,940 windows of loans, fines and incidents, with 166,154 second and
61,323 third pairs. Mask incomplete pairs. Use a separate training
dictionary per process for this supervision. For downstream tasks pool
the three outputs with weights 1, 0.5 and 0.25 and normalize. Use the
concatenated training dictionaries for those tasks. This supplies a fixed
feature even for workflows outside the three source domains.

The February loan diagnostic uses a single prefix per dossier at event
six including timestamp ties. It scores complete pairs before March 1
with the training loan dictionary. Denominators are 1,195, 1,078 and
917. The last column requires all six correct activities on the last
917 dossiers. This differs from the 48-hour transfer target below.

| Encoder and method | Pair 1 % | Pair 2 % | Pair 3 % | Entire sequence % |
| --- | ---: | ---: | ---: | ---: |
| 344k original greedy | 75.06 | 62.55 | 34.53 | **29.37** |
| 344k original top 3 | 75.06 | 62.55 | 34.53 | 29.33 |
| 344k learned greedy | 74.11 | 62.28 | 34.35 | 28.54 |
| 344k learned top 3 | 74.11 | 62.62 | 34.68 | 28.32 |
| 344k locked first, learned top 3 | 75.06 | 62.59 | 34.24 | 28.93 |
| Compact original greedy | 74.98 | 62.74 | 34.68 | 29.23 |
| Compact original top 3 | 74.98 | 62.77 | 34.68 | 29.23 |
| Compact learned greedy | 73.11 | 59.34 | 32.17 | 27.84 |
| Compact learned top 3 | 73.11 | 62.74 | 34.71 | 27.84 |
| Compact locked first, learned top 3 | 74.98 | 62.74 | 34.71 | 29.23 |

After observing first-pair regression, a diagnostic bypassed the adapter
at step one with the same weights. This recovered the compact baseline.
The locked variants are exploratory and excluded from official selection.
The largest drop came from seed 41. On that seed learned top 3 found
237 complete sequences versus 269 for greedy 344k, and 226 versus 268
for compact.

## 2. Train risk on held-out predictions

Both native encoders and their original decision components have seen
all 1,000 training labels. To avoid leaking those labels into held-out
predictions, split training contexts into five folds of 200, grouping
duplicates. Fit fresh auxiliary classifiers per workflow and fold on
the other four folds. They see only generic frozen E5 segment embeddings
and the Cartesian option schema. Exclude all supervised priors, native
features and readouts. The auxiliary classifiers get 116, 123 and 138
of 1,000 held-out decisions correct across seeds.

Fit a regularized logistic success model to these predictions using
tuple mass, top-two gap, negative entropy, minimum and mean field
confidence and workflow indicators. Transfer the coefficients to the
native decision scores. This is cross-fitting of a proxy. The original
NCM stack has no fold-specific checkpoints. Fit the existing hierarchical
calibrator on validation with the transferred score as an extra covariate.

| Score | Raw mean success % | Raw Brier | Raw errors / accepts at 0.95 | Correct in calibrated top tenth |
| --- | ---: | ---: | ---: | ---: |
| Previous full 344k | 69.05 | 0.4950 | 356 / 403 | 52 / 120 |
| 344k selective tuple mass | 26.09 | 0.1538 | 0 / 0 | 49 / 120 |
| 344k guard | 29.12 | 0.1601 | 0 / 0 | 49 / 120 |
| Previous full compact | 59.83 | 0.4263 | 266 / 295 | 55 / 120 |
| Compact protected | 28.15 | 0.1517 | 0 / 0 | 52 / 120 |

The most overconfident accepts disappear. The same 344k logits with
tuple mass alone do slightly better on Brier. A raw cutoff of 0.95 is
a diagnostic only. Follow the [independent risk protocol](stream-results.md#routing-and-abstention)
with the existing one-sided exact binomial correction. Even the best
calibrated upper risk bound across thresholds and seeds is 69.42% for
344k greedy, 73.89% for guard and 69.42% for protected. No raw, learned,
calibrated or per-field threshold qualifies. At zero certified coverage,
conditional error is undefined. With 100 risk dossiers even perfect field
predictions cannot meet the corrected sample requirement. The joint
Brier tolerance remains V0 + 0.01, or 0.0490. Its absolute value also
depends on how often the underlying event succeeds.

## 3. Abstain on unsupported temporal relations

Add an unknown state alongside confirmed, absent, revoked and
contradictory. Estimate a cosine threshold halfway between self-similarity
and the largest match among distinct training connectors or synthetic
mixtures of different operators. Also reject operator probabilities
below 0.8 for the winning class. Unsupported links carry no confirmed
status mass. This drives memory risk to one while preserving the host
veto. The explicit resolver runs on controlled plan clauses. Official
typed decisions use the shared representation learned on the training
vocabulary and have no explicit clause parser.

Per architecture across three seeds, the support check accepts all 93
known connector presentations. It rejects 33/33 presentations of
11 held-out connectors and 36/36 compound operators. In a separate
probe, a longest-match parser splits two known statuses around a free
connector. It rejects 162/162 presentations of three new phrases. The
parser requires recognizable boundary phrases. These controlled tests
do not establish open-ended language understanding.

| Memory | Conflicts accepted / 4,992 | Reverse accepts | Reverse errors | Optimal plans on nine views % |
| --- | ---: | ---: | ---: | ---: |
| 344k previous full | 606 | 95 | 0 | 73.69 |
| 344k selective without support check | 605 | 95 | 0 | 73.63 |
| 344k with check | 0 | 0 | 0 | 75.34 |
| Compact previous full | 507 | 118 | 54 | 72.17 |
| Compact selective without support check | 507 | 118 | 54 | 72.17 |
| Compact with check | 0 | 0 | 0 | 73.59 |

These are pre-host counts over repeated simulated scenarios. The host
already blocks all parsed conflicts. The check rejects useful novelty
too, including 95 correct retrospective decisions for 344k and 64 for
compact. Neither protected model accepts any of the 768 withdrawal
cases. On the nine plan views the 344k still makes 242 errors on 3,022
pre-host accepts and compact makes 193 on 2,778. Keep the host checks.

## 4. Distill corrections selectively

Train each decision head for 320 updates of 48 dossiers under matched
sampling with the encoders and forecasts frozen. Share the temporal
state objective. For the greedy and learned controls use the previous
preservation loss. With selective distillation, separate the 267 training
dossiers whose smallest top-two target gap across fields is below 0.05.
Retain the native posterior on these ambiguous examples. For clearer
examples protect existing correct margins, double the classification
weight on E5-only wins and encourage a 0.25 margin on those corrections.
Use ordinary classification with native regularization if both fail.
Between 24 and 47 clear E5-only wins remain per 344k seed and 53 to 90
per compact seed. The teacher runs offline. Adding risk reuses the same
decision weights.

| Relative to native encoder on test | New correct | Lost correct | Recovered E5-only wins |
| --- | ---: | ---: | ---: |
| 344k greedy | 23 | 16 | 4 / 77 |
| 344k learned top 3 | 17 | 17 | 3 / 77 |
| 344k selective | 8 | 11 | 2 / 77 |
| Compact greedy | 18 | 22 | 8 / 80 |
| Compact learned top 3 | 16 | 20 | 5 / 80 |
| Compact selective | 7 | 12 | 2 / 80 |

Preservation reduces regressions, but it sacrifices more new wins than
it saves. These are counts across repeated predictions on 400 dossiers.

## Transfer across processes

Reuse the [four chronological cohorts](foresight-results.md#external-transfer-and-abstention).
Fit one supervised readout per process for 320 batches of 96, predicting
the next pair within 48 hours including empty slots. Keep frozen encoders,
separate calibration and risk cohorts and the four-process correction.
The test cohorts contain 1,403 loans, 1,215 international and 2,422
domestic travel cases and 1,692 payments. Unseen targets count as misses.

| Frozen features | Loans % | International % | Domestic % | Payments % | Loans coverage % | Loans errors / accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 72.32 | 50.78 | 56.73 | 56.19 | 49.94 | 9 / 2,102 |
| One-hot | 75.62 | 53.53 | 57.29 | 56.13 | 53.79 | 3 / 2,264 |
| E5 | 74.89 | 52.15 | 54.86 | 56.23 | 52.58 | 1 / 2,213 |
| Native 344k | 75.22 | 52.65 | 55.11 | 56.07 | 53.31 | 1 / 2,244 |
| 344k single future | 75.36 | 52.65 | 57.40 | 55.97 | 53.74 | 0 / 2,262 |
| 344k greedy | 75.41 | 52.84 | 55.42 | 55.93 | 53.60 | 0 / 2,256 |
| 344k learned top 3 | 75.34 | 52.87 | 57.49 | 55.93 | 53.43 | 0 / 2,249 |
| 344k learned + cross-fitted risk | 75.34 | 52.87 | 57.49 | 55.93 | 53.53 | 1 / 2,253 |
| 344k locked first | 75.36 | 52.54 | 55.09 | 55.89 | 53.31 | 0 / 2,244 |
| Native compact | 75.29 | 52.92 | 54.87 | 55.89 | 53.58 | 0 / 2,255 |
| Compact single future | 75.53 | 52.98 | 55.11 | 55.93 | 53.53 | 0 / 2,253 |
| Compact greedy | 75.41 | 52.57 | 57.06 | 55.93 | 53.60 | 1 / 2,256 |
| Compact learned top 3 | 75.34 | 52.92 | 54.93 | 55.73 | 53.72 | 5 / 2,261 |
| Compact learned + cross-fitted risk | 75.34 | 52.92 | 54.93 | 55.73 | 53.72 | 5 / 2,261 |
| Compact locked first | 75.53 | 52.78 | 55.24 | 55.75 | 53.67 | 5 / 2,259 |

For the added risk rows refit the actual process readout on four of five
training folds, predict on the fifth and fit logistic success on the
concatenated outcomes. Supply its logit to the process calibrator.
Only readouts are cross-fitted. Loan representation training includes
training traces from that process. Loan Brier changes from 0.1166 to
0.1157 for 344k and from 0.1166 to 0.1160 for compact.

Only loans qualify. Greedy 344k accepts 748 to 754 per seed, including
115 empty-pair forecasts in each seed. The largest nominal one-sided
95% test upper error bound for this model is 0.40%. Repeated seeds
share the same 1,403 cases. Transfer results do not authorize a change
to the official default.

## Reproduction

Prepare [the previous data and weights](foresight-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2. Run on
CUDA sequentially. Keep caches, checkpoints, policies and logs under
the ignored runs directory.

```sh
python scripts/refeed_roll.py
python scripts/refeed_fit.py data/typed_decisions
python scripts/refeed_official.py data/typed_decisions
python scripts/refeed_official.py data/typed_decisions --replay
python scripts/refeed_roll.py --audit
python scripts/refeed_transfer.py
python scripts/refeed_audit.py data/typed_decisions
python scripts/refeed_official.py data/typed_decisions --replay
pytest -q tests/test_refeed.py
```

The audit reloads frozen weights, compares raw and calibrated confidence,
checks V0 on perturbed inputs and computes additional paired intervals.
Use the first replay for the main table. The second measures timing
variability with unchanged policies.
