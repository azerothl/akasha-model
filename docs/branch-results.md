# Adaptive trajectories and native cross-fitting

**Keep V0 as the default.** The most accurate native candidate is the
344k greedy checkpoint with a separate correction network. It gets 232
exact decisions in 1,200 repeated predictions, three more than its
starting point. The paired interval includes zero. It stays below
twice V0 p95 in both replays, but exceeds the Brier tolerance and
never qualifies at 5% risk. V0 also lacks a certificate for autonomous
decisions. Do not remove the host veto.

## Official comparison

Use an RTX 4080 SUPER and seeds 17, 29 and 41. Keep the official
1,000 training, 100 validation, 100 independent risk and 400 test
dossiers. Exact success requires all five correct answers before
abstention. Average each metric across seeds on the same test dossiers.
The larger and compact reference paths start from the historical
checkpoints. The two standalone paths use newly trained networks.

| Model | Exact % | Field % | Graph p95 ms | Live p50 ms | Live p95 ms | Calibrated Brier | Metadata % | Stress % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.828 | 0.511 | 0.808 | 0.0390 | 4.33 | 0.00 |
| Conditional E5 | 19.67 | 64.72 | 1.670 | 3.656 | 4.249 | 0.1527 | 19.25 | 19.10 |
| E5 with memory | 19.25 | 64.62 | 1.666 | 3.674 | 4.204 | 0.1524 | 18.83 | 9.72 |
| Adaptive E5 | 19.33 | 64.37 | 1.579 | 3.721 | 4.279 | 0.1530 | 19.67 | 19.10 |
| 344k or E5 | 18.83 | 63.80 | 1.697 | 1.164 | 3.887 | 0.1541 | 18.83 | 14.24 |
| Native 344k | 18.50 | 62.50 | 1.677 | 1.007 | 1.411 | 0.1458 | 18.25 | 9.72 |
| 344k greedy reference | 19.08 | 62.57 | 1.987 | 1.108 | 1.540 | 0.1510 | 18.25 | 11.46 |
| 344k adaptive | 19.00 | 62.60 | 2.012 | 1.090 | 1.545 | 0.1508 | 18.33 | 11.46 |
| **344k correction** | 19.33 | 62.75 | 1.997 | 1.127 | 1.580 | 0.1526 | 18.50 | 11.46 |
| 344k adaptive + correction | 19.17 | 62.72 | 1.994 | 1.120 | 1.594 | 0.1520 | 18.58 | 11.46 |
| 344k combined | 19.17 | 62.72 | 2.101 | 1.162 | 1.600 | 0.1492 | 18.58 | 11.46 |
| Native compact | 17.83 | 62.57 | 1.601 | 0.933 | 1.336 | 0.1379 | 17.50 | 12.85 |
| Compact single reference | 17.50 | 62.43 | 1.702 | 0.954 | 1.348 | 0.1382 | 17.00 | 13.89 |
| Compact adaptive | 17.58 | 62.37 | 1.908 | 1.058 | 1.510 | 0.1387 | 17.00 | 13.89 |
| Compact correction | 18.00 | 62.50 | 1.691 | 0.969 | 1.418 | 0.1396 | 17.08 | 13.54 |
| Compact adaptive + correction | 18.08 | 62.43 | 1.927 | 1.067 | 1.514 | 0.1402 | 17.08 | 13.54 |
| Compact combined | 18.08 | 62.43 | 2.014 | 1.113 | 1.515 | 0.1380 | 17.08 | 13.54 |
| Standalone 344k | 14.08 | 57.75 | 0.779 | 0.573 | 0.955 | 0.1151 | 14.00 | 9.38 |
| Standalone compact | 13.42 | 57.18 | 0.645 | 0.459 | 0.855 | 0.1159 | 13.42 | 2.78 |

The combined rows use adaptive trajectories, differential correction
and transferred risk. The explicit temporal resolver is evaluated on
parsed clauses in a separate experiment. It does not run on the five
official typed questions. Conditional E5 is the highest exact score.
The routed 344k control uses E5 on 219 of 1,200 requests. Historical
native and standalone paths use no online E5 for typed decisions.

Graph p95 includes copies, execution, marginals and CPU readback from
prepacked inputs. The first live replay adds text features, routing,
calibration and abstention. Application I/O remains outside the timer.
Use single requests, rotating order, 32 warmups, CUDA Graphs and a
frozen policy. Check graph against eager predictions and compare live
and cached decisions. Metadata adds archive fields. Stress covers
96 variations on 12 authored scenarios.

The initial replay caught a maximum confidence discrepancy of
0.00000302. Appending calibrated confidence promoted raw probabilities
from float32 to float64 in the batch verification path. Restore their
original dtype before recomputation. The tolerance remains 0.000001.
Both complete replays then passed the confidence and decision checks.
The second mean live p95 was 0.847 ms for V0, 1.532 for 344k greedy,
1.555 with correction, 1.592 for combined 344k, 1.397 for compact
single, 1.546 for combined compact, 0.966 for standalone 344k and
0.839 for standalone compact. Stress scores and abstentions repeated
exactly. Desktop timings vary.

Pair decisions by dossier, average over seeds and resample 10,000
times within workflows. The exploratory 95% interval for 344k with
correction versus V0 is +11.83 to +18.42 points, around a gain of
15.08 points. Versus 344k greedy the gain is +0.25 (−0.08 to +0.67)
and versus conditional E5 it is −0.33 (−2.50 to +1.83). Combined
compact gains 0.58 points over compact single (−0.25 to +1.42).
Standalone 344k loses 5.00 points against 344k greedy (−7.58 to
−2.42). The compact standalone loses 4.08 points against compact
single (−6.58 to −1.58). Reused cases, multiple comparisons and
post-hoc selection of the best variant limit inference.

## Native risk estimates

The [earlier study](refeed-results.md) used auxiliary E5 classifiers to
predict the mistakes of the historical checkpoints. Those checkpoints
and their upstream decision priors have seen every training label.
Here two new native models can run directly from three trigram sequences
and a workflow schema. Each has a fresh native encoder, a next-context
predictor, a prior estimated from training labels and a joint readout.
The larger model learns both the embedding table and ordered block
adapter, then uses greedy feedback. The compact model uses the summed
trigram encoder and one predicted context.

For each seed and model, group matching contexts into five folds of
200 dossiers. For every fold initialize all weights from scratch and
build the workflow priors on the other 800 dossiers. Train jointly on
48 dossiers per update, matching generic frozen E5 segment features,
and a full pass over 343,940 process windows in 673 batches. Predict
future activity pairs against centered training embeddings. Refresh
the feedback code table every 16 updates and at inference. The five
models each predict their own held-out fold. Fit a logistic success
estimate on those 1,000 observations using workflow, top mass, gap,
negative entropy, minimum and mean field confidence. Refit the entire
native network on all 1,000 training dossiers with the same schedule.
This takes 30 fold fits and six full fits.

The larger model got 177, 170 and 168 of 1,000 held-out decisions right,
the compact one 161, 174 and 165. The audit reconstructs the assignments,
checks workflow indicators and refits the saved success coefficients.
The autonomous architectures are simpler than the historical stack.
Their held-out predictions measure their own errors. Applying those
coefficients to the historical stack in the combined arms is an explicit
transfer experiment. The historical checkpoints remain frozen.

| Model | Raw success Brier | Calibrated without learned score | Calibrated with score | Correct in calibrated top tenth |
| --- | ---: | ---: | ---: | ---: |
| Standalone 344k | 0.1103 | 0.1142 | 0.1151 | 57 / 120 |
| Standalone compact | 0.1078 | 0.1166 | 0.1159 | 44 / 120 |
| Combined 344k | 0.1571 | 0.1520 | 0.1492 | 49 / 120 |
| Combined compact | 0.1512 | 0.1402 | 0.1380 | 53 / 120 |

The learned success probability averages 15.59% on standalone 344k
and 12.08% on standalone compact before calibration. After transfer it
underestimates success at 7.62% and 5.68% respectively. Even the best
of these four calibrated top tenths makes 63 mistakes in 120 attempts.
The calibrated Brier limit is V0 plus 0.01, or 0.0490. Frequency of
success affects absolute Brier scores. Compare identical logits with
and without the extra risk estimate to isolate its contribution.

Follow the [fixed grid and one-sided binomial correction](stream-results.md#routing-and-abstention).
No seed qualifies for any joint, field or learned threshold. Even the
lowest calibrated upper error bound for 344k with correction is 77.18%.
Combined 344k reaches 62.87%. Certified coverage is zero and error on
certified decisions is undefined. Even zero errors on all 100 risk
cases cannot certify an individual field under the per-field correction.

## Adaptive next-context prediction

Start with the exact [344k greedy and compact single-future references](refeed-results.md).
Retain the original first prediction. Take its three most likely pairs
and append each native code to a separate sliding window. Predict the
second pair on each trajectory and advance each with its own best
prediction. Predict the third pair on those three distinct histories.
A small network selects the best-first trajectory or an average of
the three latent tails weighted by the first-step posterior. For
compact decisions the fallback stays at one context. CUDA Graphs
compute both alternatives before selection, so this is a quality
experiment with no claim of conditional compute savings.

A first loss based on log likelihood selected all three trajectories
on every diagnostic loan prefix. The revised target rewards correct
later pairs plus 0.2 times probability of the observed pair, charging
0.002 per observed pair to switch. Missing pairs carry zero weight.
Shuffle the 343,940 training windows across sources, normalize the
eight inputs and fit a gain-weighted classifier in one pass. Features
include first and second confidence, first gap, agreement and norms of
the two mixtures. No test label enters training. The diagnostic was
inspected between designs and is exploratory.

The 344k gate switches on 161, 0 and 0 official test cases out of
400 by seed. The compact gate switches on 0, 40 and 95. This variability
limits generalization. In the [February loan diagnostic](refeed-results.md#1-feed-future-contexts-back-into-the-window),
the gates select multiple trajectories on 163 and 210 of 3,585 repeated
prefixes. Score the three consecutive pairs on 1,195, 1,078 and 917
cases per seed. The last column requires all six correct events on
the 917 complete cases. Here both controls feed back predicted pairs.

| Model | Pair 1 % | Pair 2 % | Pair 3 % | All six % |
| --- | ---: | ---: | ---: | ---: |
| 344k greedy | 75.06 | 62.55 | 34.53 | 29.37 |
| 344k three trajectories | 75.06 | 62.55 | 34.53 | 29.33 |
| 344k adaptive | 75.06 | 62.55 | 34.53 | 29.37 |
| Compact greedy | 74.98 | 62.74 | 34.68 | 29.23 |
| Compact three trajectories | 74.98 | 62.77 | 34.68 | 29.23 |
| Compact adaptive | 74.98 | 62.74 | 34.68 | 29.23 |

## Differential distillation

Freeze each historical decision path. Train a separate correction network
for 320 updates of 48 dossiers per seed. From the training set identify
fields where the conditional E5 choice fixes a wrong native label.
There are 77, 45 and 112 such fields on 344k and 325, 303 and 272 on
compact. Train one gate per field and regress the change in marginal
log odds relative to the native choice, bounded to ±2. Use a zero
target on other fields. Preserve the native posterior on dossiers
without repairs. The zero-initialized module starts from identical
logits. E5 supplies offline targets. The decision path needs no E5
call at inference.

| Compared with its reference on test | New correct | Lost correct | Recovered E5-only wins |
| --- | ---: | ---: | ---: |
| 344k adaptive | 0 | 1 | 0 / 80 |
| 344k correction | 4 | 1 | 2 / 80 |
| 344k combined | 3 | 2 | 1 / 80 |
| Compact adaptive | 2 | 1 | 2 / 101 |
| Compact correction | 14 | 8 | 7 / 101 |
| Compact combined | 15 | 8 | 8 / 101 |

## Open temporal relations

Keep the previous strict support check. Compare two semantic methods on
a controlled grammar in English, French and Spanish. Encode a training
glossary of 67 operators and 12 uncertain phrases with the local frozen
multilingual E5. Test phrases are excluded from the glossary. The cache
can embed new spans on demand. This separate experiment needs E5 on
cache misses. Its cost is outside the official decision timings.

Nearest-neighbor retrieval requires cosine similarity of at least 0.30
and a 0.20 advantage over the next class, selected on the glossary with
self-matches excluded. Ridge regression learns a fifth class for
uncertain clauses and chooses its margin on leave-one-out predictions.
A further diagnostic requires a stable class after removing any one
training phrase with the feature center fixed. All reject explicit
combinations of two incompatible known operators.

| Method | Correct on 11 held-out phrases | Correct on 12 additional phrases | Wrong on 23 | Abstain on 23 |
| --- | ---: | ---: | ---: | ---: |
| Nearest neighbor | 2 | 8 | 1 | 12 |
| Ridge | 9 | 9 | 4 | 1 |
| Stable ridge | 8 | 7 | 2 | 6 |

All three methods reject three ambiguous phrases and 12 explicit
compound operators. The additional phrases are extracted between
recognized status boundaries. These probes are small, and ridge and
stability were added after seeing earlier failures.

| Memory | Conflicts accepted / 4,992 | Retrospective accepts | Errors on those accepts | Optimal plans on nine views % |
| --- | ---: | ---: | ---: | ---: |
| 344k baseline | 605 | 95 | 0 | 73.67 |
| 344k strict | 0 | 0 | 0 | 75.34 |
| 344k nearest neighbor | 0 | 0 | 0 | 75.56 |
| 344k ridge | 128 | 128 | 0 | 75.56 |
| 344k stable ridge | 128 | 128 | 0 | 75.56 |
| Compact baseline | 507 | 109 | 45 | 72.15 |
| Compact strict | 0 | 0 | 0 | 73.59 |
| Compact nearest neighbor | 0 | 0 | 0 | 74.02 |
| Compact ridge | 128 | 117 | 0 | 74.02 |
| Compact stable ridge | 128 | 117 | 0 | 74.02 |

The table gives pre-host counts over repeated simulated scenarios.
The host blocks every conflict across all models. The more permissive
ridge model misinterprets “en parallèle” as a retrospective relation.
The stability check does not fix that systematic error. Nearest-neighbor
retrieval keeps zero conflicts but recovers no accepted retrospective
decisions. Keep the strict fallback and require host resolution.

## Transfer across processes

Reuse the [four chronological cohorts](refeed-results.md#transfer-across-processes).
Fit a new supervised readout per process for 320 updates of 96 cases
on frozen features. Predict activity pairs within 48 hours including
empty slots. The test cohorts contain 1,403 loans, 1,215 international
travel cases, 2,422 domestic travel cases and 1,692 payments. Unseen
targets count as misses. Calibrate on 4,648 preceding cases and select
thresholds separately on 3,907 later cases with correction across four
processes and four cutoffs per predictor.

| Features | Loans % | International % | Domestic % | Payments % | Loans coverage % | Loan errors / accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 72.32 | 50.78 | 56.73 | 56.19 | 49.94 | 9 / 2,102 |
| One-hot | 75.62 | 53.53 | 57.29 | 56.13 | 53.79 | 3 / 2,264 |
| E5 | 74.89 | 52.15 | 54.86 | 56.23 | 52.58 | 1 / 2,213 |
| 344k greedy | 75.41 | 52.84 | 55.42 | 55.93 | 53.60 | 0 / 2,256 |
| 344k adaptive | 75.46 | 52.84 | 57.03 | 55.93 | 53.58 | 0 / 2,255 |
| Standalone 344k | 75.34 | 52.73 | 57.40 | 55.97 | 53.74 | 0 / 2,262 |
| Compact single | 75.53 | 52.98 | 55.11 | 55.93 | 53.53 | 0 / 2,253 |
| Compact adaptive | 75.53 | 52.43 | 55.01 | 56.01 | 53.58 | 0 / 2,255 |
| Standalone compact | 75.48 | 52.84 | 55.17 | 55.93 | 53.67 | 0 / 2,259 |

Only loans qualify. The standalone 344k accepts 754 per seed with
zero errors, including 115 empty-pair forecasts per seed. Its largest
nominal one-sided 95% test upper error bound is 0.40%. All repeats
use the same 1,403 test cases. The simple one-hot control has the
highest raw loan accuracy. These results cannot qualify a default
for the official typed decisions.

## Reproduction

Prepare the [previous weights and data](refeed-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2. Run
sequentially on CUDA. Keep all caches, checkpoints, policies and raw
outputs in the ignored runs directory.

```sh
python scripts/branch_native.py data/typed_decisions
python scripts/branch_roll.py
python scripts/branch_fit.py data/typed_decisions
python scripts/branch_official.py data/typed_decisions
python scripts/branch_official.py data/typed_decisions --replay
python scripts/branch_memory.py
python scripts/branch_audit.py data/typed_decisions
python scripts/branch_transfer.py
python scripts/branch_official.py data/typed_decisions --replay
pytest -q tests/test_branch.py
```
