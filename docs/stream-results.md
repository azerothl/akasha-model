# Multi-process NCM, latency-aware E5 routing and hierarchical confidence

Keep V0 as the default. The new routed model gets three more five-field
decisions right across 1,200 evaluations than the [previous contextual
route](cascade-results.md). The uncertainty interval includes zero.
The latency-constrained version never calls E5 on the test set. No model,
including V0, qualifies for automatic decisions at 5% risk.

## Official GPU comparison

RTX 4080 SUPER, seeds 17, 29 and 41. Preserve the official 1,000 training,
100 validation, 100 independent risk and 400 test dossiers. Each seed
uses the same cases. Exact requires all five fields. Accuracy is measured
before abstention. Brier measures squared error of the probability of
getting the whole dossier right. Lower is better, and the score depends
on how often the model succeeds.

| Model | E5 calls % | Exact % | Field % | Graph p95 ms | Live median ms | Live p95 ms | Raw Brier | Calibrated Brier | Metadata % | Stress % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0 | 4.25 | 47.73 | 0.659 | 0.457 | 0.753 | 0.0406 | 0.0390 | — | — |
| Conditional E5 | 100 | **19.67** | **64.72** | 1.127 | 3.579 | 4.131 | 0.1507 | 0.1527 | 19.25 | 19.10 |
| E5 with memory | 100 | 19.25 | 64.62 | 1.155 | 3.601 | 4.182 | 0.1490 | 0.1524 | 18.83 | 9.72 |
| Adaptive E5 | 100 | 19.33 | 64.37 | 1.144 | 3.598 | 4.135 | 0.1480 | 0.1530 | 19.67 | 19.10 |
| Native decision | 0 | 17.25 | 62.13 | 1.140 | 0.915 | 1.239 | 0.1428 | 0.1389 | 17.08 | 13.89 |
| Native contextual | 0 | 17.92 | 62.50 | 1.189 | 0.918 | 1.294 | 0.1476 | 0.1404 | 17.42 | 10.76 |
| Replay control | 0 | 17.25 | 62.55 | 1.197 | 0.914 | 1.258 | 0.1456 | 0.1382 | 17.83 | 10.42 |
| Process | 0 | 17.25 | 62.55 | 1.205 | 0.911 | 1.299 | 0.1449 | 0.1372 | 17.83 | 10.76 |
| Multilingual | 0 | 17.58 | 62.45 | 1.184 | 0.912 | 1.354 | 0.1472 | 0.1381 | 17.92 | 10.42 |
| Joint | 0 | 17.75 | 62.57 | 1.177 | 0.901 | 1.313 | 0.1479 | 0.1406 | 18.42 | 10.42 |
| Contextual or E5 | 19.83 | 18.58 | 63.60 | 1.191 | 1.097 | 3.832 | 0.1480 | 0.1489 | 18.08 | 14.93 |
| Joint or E5 | 21.08 | 18.83 | 64.05 | 1.173 | 1.090 | 3.870 | 0.1499 | 0.1513 | 19.00 | 17.71 |
| Decision or E5, constrained | 0.33 | 17.25 | 62.15 | 1.115 | 0.962 | 1.350 | 0.1427 | 0.1405 | 16.92 | 13.89 |
| Contextual or E5, constrained | 0.33 | 17.83 | 62.45 | 1.177 | 0.988 | 1.367 | 0.1471 | 0.1406 | 17.17 | 10.76 |
| Joint or E5, constrained | 0 | 17.75 | 62.57 | 1.196 | 0.989 | 1.451 | 0.1479 | 0.1406 | 18.42 | 10.42 |

Average per-seed percentiles for one request at a time, rotating order
after 32 warmups. Graph timing includes dispatch, copies, CUDA Graph
execution, marginal probabilities and CPU readback with semantic inputs
and descriptors prepared. Live replay adds semantic packing, encoding,
routing features, host calibration and abstention. Common base inputs
remain packed. These timings exclude application I/O. The earlier graph
benchmark omitted field marginals. Base graphs matched eager outputs.
Live decisions and dispatch matched cached predictions, and per-request
confidence and abstention matched batch evaluation.

Metadata adds archival fields to test cases. Stress uses 96 authored
variations of 12 hypothetical scenarios. Estimate exploratory 95%
intervals by averaging seed differences per dossier and drawing 10,000
paired bootstrap samples within workflows. Joint routing gains 0.25
percentage points over contextual routing [−0.83, +1.33]. Relative to
the replay control, process gains 0.00 [−0.42, +0.42], multilingual
+0.33 [−0.25, +0.92] and joint +0.50 [−0.08, +1.08]. Constrained joint
versus native decision gives +0.50 [−1.17, +2.08]. The test set has been
reused across experiments and these intervals do not correct for model
selection.

## Forecasting and distillation

Use only completed activity names and UTC timestamps from verified XES
archives. For each distinct time, consume all ties, left-pad the last
six events and encode three ordered pairs. Predict a normalized
384-dimensional context for the first two strictly later events. Skip
targets missing either event before the cutoff. Compare against all
centered, normalized E5 target pair vectors for that process at
temperature 0.08.

| Pretraining source | Source traces | Available windows | Distinct target pairs |
| --- | ---: | ---: | ---: |
| [BPI Challenge 2012 loans](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f) | 13,087 | 38,854 | 112 |
| [Road Traffic Fine Management Process](https://doi.org/10.4121/uuid:270fd440-1057-4fb9-89a9-b699b47990f5) | 150,370 | 254,660 | 64 |

Keep loans starting in October or November 2011 with the sixth event
plus 48 hours before December 1. Cut fines at January 1, 2015. The
293,514 windows form the sampling pool. Each process-enabled run draws
9,600 windows per source with replacement, alternating batches of 64.

Start from the contextual adapter over the frozen decision student.
Replay E5 vectors and both joint decision distributions using 24 training
dossiers and 64 phrases per step. Compare replay alone, process prediction,
multilingual training and both objectives together. Match random draws
and 300 optimizer updates across variants. Auxiliary losses add compute.
Multilingual batches use 48 triples from training phrases in English,
French and Spanish. Align equivalent statuses across variants, separate
opposites and learn status and update relations. Official inference uses
the resulting encoder. The forecast projection is auxiliary during
training and evaluated separately on the travel task.

## Routing and abstention

Estimate the clipped E5 log probability gain from validation descriptors
by ridge regression before running one encoder. The regular gate targets
20% E5 usage on validation. The constrained gate maximizes summed predicted
gain above 0.02 under a validation p95 budget of twice V0. It permits up
to four E5 calls per rolling 100 requests. The estimated budgets before
host calibration were 0.799, 1.171 and 0.982 ms. If no eligible threshold
fits, use native inference. Even native inference can exceed the budget.
Only seed 29 admitted E5 for the decision and contextual routes. The
joint route always fell back. In live replay its p95 exceeded twice V0
for seed 41 (1.458 versus 1.414 ms). The quota alone cannot guarantee
latency.

For each winning field value, sum the probability of every tuple sharing
that value. Fit regularized logistic confidence with shared, workflow,
field and interaction terms. Produce out-of-fold predictions on validation
with five folds grouped by dossier. Fit a second logistic model using
tuple probability, minimum and product of field confidences, and workflow.
Cap joint confidence at the weakest field. Validation also trains the
router. Only the independent risk split selects abstention thresholds.

Use one-sided exact binomial upper bounds at a 5% error limit. For each
frozen predictor, correct across four thresholds (0, 0.1, 0.25, 0.5)
for joint correctness. Check raw and calibrated scores separately.
For fields, split alpha across five fields and four thresholds (0.8,
0.9, 0.95, 0.99). With zero observed errors the upper bound is
`1 - alpha_adjusted ** (1 / n)`. This requires 86 accepted cases for a
tuple and 117 per field. Even a perfect field on all 100 risk cases
would have a 5.82% upper bound. The joint failure also reflects actual
errors. Even the lowest calibrated bound for joint routing across seeds
and thresholds was 81.38% (21 errors in 33 accepted risk cases).

Every seed and arm fails. Certified coverage is zero, so error among
certified decisions is undefined. All alternative joint Brier scores
exceed the pilot tolerance of V0 + 0.01. No threshold was relaxed.

## Transfer and failure cases

Hold [International Declarations](https://doi.org/10.4121/uuid:2bbf8f6a-fc50-48eb-aa9e-c4ea5ef7e8c5)
out of pretraining. From 6,449 traces, forecast once at the sixth
completed event, consuming ties and retaining five elapsed gaps. Use
the next two events within 48 hours, padding missing slots. Exclude
horizons crossing a UTC partition boundary. Train a dedicated head on
3,167 cases from January 2017 through May 2018. Fit confidence on 1,091
June–July cases, select thresholds on 846 August–September cases and
test on 1,215 October–December 2018 cases. Ten test targets outside the
64 training pairs count as errors.

| Frozen representation or control | Exact pair % |
| --- | ---: |
| Last activity | 52.67 |
| V0 | 50.78 |
| E5 | 52.15 |
| Training vocabulary one-hot | **53.53** |
| Native decision | 52.92 |
| Native contextual | 52.21 |
| Replay | 52.04 |
| Process | 52.89 |
| Multilingual | 52.92 |
| Joint | 52.67 |
| Process with forecast | 52.81 |
| Joint with forecast | 52.98 |

The frequency control runs once. Learned heads train for 320 updates
of 96 examples. Adding the forecast gives the head 384 extra inputs
and increases capacity. This is supervised adaptation. The best neural
result trails one-hot encoding. No travel model qualified at 5% risk
using the corrected 0.8, 0.9, 0.95, 0.98 grid.

On nine controlled plan views of 384 cases each, contextual achieves
77.22% optimal decisions versus 76.06% joint and 73.87% decision.
French corrections fall from 86.89% contextual to 82.20% joint.
Under the earlier memory guard, errors among accepted plans fall from
336/3,470 to 290/3,466. On separate simultaneous contradictions the
same guard accepts 336/4,992 joint cases versus 128/4,992 contextual.
Requiring host resolution of parsed changes blocks all those conflicts.
Static errors remain. Counts include three seed repeats.

## Reproduction

Prepare the [contextual checkpoints and caches](cascade-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2. Use the
original version 1 compressed XES files from the three linked records.
Keep loans at `runs/cascade/bpi.xes.gz` and place fines and travel in
`runs/stream/fines.xes.gz` and `runs/stream/travel.xes.gz`. The loader
checks each SHA-256. Keep data, policies, weights and run output local.
Run sequentially on CUDA. The final command reloads the fitted policies
and measures live inference. New timing measurements can change the
validation cutoffs when fitting again.

```sh
python scripts/stream_data.py
python scripts/stream_fit.py data/typed_decisions
python scripts/stream_transfer.py
python scripts/stream_official.py data/typed_decisions
python scripts/stream_official.py data/typed_decisions --replay
```
