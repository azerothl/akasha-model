# Compact next-context transfer and conditional refinement

**Keep V0 as the default.** On the official test the corrected 344k still
leads native models at 19.33% exact. The strongest compact alone gets
16.42% at approximately V0 latency. Conditional execution gets 17.83%
with a higher p95 than running the corrected 344k directly. Every
candidate exceeds the calibrated joint Brier limit. No model, including
V0, qualifies for autonomous decisions at the 5% risk limit. Keep the
host veto.

## Official GPU comparison

Start with the [corrected 344k and standalone compact](branch-results.md).
V0 is the existing unmodified baseline checkpoint in the same five-field
benchmark. Keep the 1,000 training dossiers and the original splits of
100 for validation, 100 for independent risk selection and 400 for test.
Each of seeds 17, 29 and 41 sees the same test dossiers. Aggregate over
seeds. The 1,200 predictions represent 400 distinct cases. Count an exact
hit only when all five decisions are correct before abstention.

| Model | Exact % | Field % | Joint Brier | Graph p95 ms | Live p50 ms | Live p95 ms | Repeat p95 ms | Metadata % | Stress % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.0390 | 0.817 | 0.487 | 0.792 | 0.793 | 4.33 | 0.00 |
| Conditional E5 | 19.67 | 64.72 | 0.1527 | 1.381 | 3.699 | 4.280 | 4.212 | 19.25 | 19.10 |
| 344k greedy | 19.08 | 62.57 | 0.1510 | 1.857 | 1.136 | 1.533 | 1.524 | 18.25 | 11.46 |
| 344k correction | 19.33 | 62.75 | 0.1526 | 1.898 | 1.117 | 1.514 | 1.560 | 18.50 | 11.46 |
| Standalone compact | 13.42 | 57.18 | 0.1159 | 0.598 | 0.472 | 0.824 | 0.778 | 13.42 | 2.78 |
| Compact control | 13.75 | 58.73 | 0.1191 | 0.528 | 0.416 | 0.738 | 0.739 | 13.33 | 7.64 |
| Soft | 16.42 | 60.87 | 0.1281 | 0.539 | 0.407 | 0.788 | 0.754 | 16.75 | 2.43 |
| Pairs | 16.17 | 60.13 | 0.1287 | 0.549 | 0.415 | 0.787 | 0.758 | 16.25 | 3.82 |
| Structure | 16.33 | 60.53 | 0.1275 | 0.569 | 0.411 | 0.779 | 0.811 | 16.50 | 2.43 |
| Standalone to 344k | 16.33 | 60.68 | 0.1446 | 2.247 | 1.010 | 1.830 | 1.771 | 15.83 | 2.43 |
| Standalone to 344k capped | 13.50 | 57.32 | 0.1184 | 0.707 | 0.471 | 0.864 | 0.891 | 13.50 | 2.78 |
| Soft to 344k | 17.17 | 60.85 | 0.1412 | 2.094 | 0.596 | 1.789 | 1.740 | 16.75 | 1.39 |
| Soft to 344k capped | 16.25 | 60.73 | 0.1291 | 0.638 | 0.431 | 0.906 | 0.885 | 16.75 | 2.43 |
| Structure to 344k | 17.83 | 62.00 | 0.1473 | 2.125 | 0.757 | 1.807 | 1.722 | 16.92 | 0.69 |
| Structure to 344k capped | 16.17 | 60.57 | 0.1284 | 0.678 | 0.437 | 0.858 | 0.865 | 16.33 | 2.08 |

Use an RTX 4080 SUPER with one request at a time, rotating order and
32 warmups per stream. Graph timing includes copies, any routing between
graphs, decoding and synchronous CPU readback from prepacked inputs.
The eager comparisons interleaved with graph measurements are outside
the timed calls. Live replay omits these comparisons and includes
on-demand text features, routing, joint calibration, field confidence
and masking for all models. Base question tensors are prepared in
advance. Application I/O and the separate temporal experiment are
excluded. These two timing loops have different GPU load patterns.
Use live p95 for the latency check. Timings vary on the desktop.

Capture one CUDA Graph per model and schema using the standard
test tensor layout. Only shapes and dtypes are required for replay.
Verify eager against captured predictions, both routes against their
respective individual models, and live choices, routes, confidence,
acceptance and partial masks against frozen policies. Both full replays
gave the same metadata and stress counts, route counts and abstentions.
The latency limits of twice V0 are 1.584 and 1.586 ms on the two runs.

Two further runs compare the same frozen policies with and without
partial masking. Each cell gives the two mean live p95 values in ms.
The field-enabled loop runs first in each comparison. Timing drift
also contributes to the differences.

| Model | Joint only | Joint and partial |
| --- | ---: | ---: |
| V0 | 0.689 / 0.704 | 0.803 / 0.826 |
| 344k correction | 1.387 / 1.388 | 1.484 / 1.538 |
| Standalone compact | 0.656 / 0.691 | 0.845 / 0.790 |
| Soft | 0.617 / 0.633 | 0.762 / 0.744 |
| Structure | 0.653 / 0.603 | 0.753 / 0.787 |
| Structure to 344k | 1.618 / 1.599 | 1.811 / 1.721 |

The corrected 344k sits near twice V0 on the previous joint-only
protocol. It exceeds the budget once and stays inside it once. It
meets the mean budget in both primary field-enabled runs but exceeds
twice V0 on one seed in each. Soft stays well below twice V0 throughout.

Metadata adds archive fields. Stress covers 96 variations of 12
authored scenarios. Soft and Structure each get only 7 exact hits
across 288 repeated stress predictions. The matched compact control
gets 22, the corrected 344k gets 33 and E5 gets 55. The unrestricted
Structure cascade gets just two. A higher score on the main test
does not establish robust generalization.

## 1. What transfers from the corrected 344k

All four new compacts start at the same standalone checkpoint for
each seed. Train for 673 further steps with 48 official training
dossiers per step and one pass over 343,940 windows of loans, fines
and incidents. Each step also learns a continuous representation
of the next pair of events against centered training embeddings,
with a contrastive temperature of 0.08 and a loss weight of 0.25.
The 344k label counts observed process windows. E5 supplies offline
features. Only the conditional E5 reference calls E5 online in the
official test.

* **Compact control** continues with hard labels and the future objective.
* **Soft** uses the corrected 344k distribution over valid tuples at
  temperature 2 with KL weight 4 and hard-label weight 0.3.
* **Pairs** adds ten zero-initialized tables for pairwise field
  interactions. Match their induced pair marginals to the teacher with
  mean KL weight 0.5. The correction to tuple scores has scale 0.25.
* **Structure** also matches segment codes, the predicted future and
  the hidden decision vector by cosine similarity. Discard the hidden
  alignment projection after training.

The schedule, cases and seed are matched. The pair heads and extra
losses cost additional compute. The corrected teacher has seen training
labels. Its outputs supply training targets only. The starting compact
has its original auxiliary risk logit. All new versions use the common
calibrator without that logit. Compare against the continued control
to isolate the change of objective.

Pair predictions by dossier, average over seeds and resample within
workflows 10,000 times. Soft gains 3.00 points over the starting compact
(95% interval +1.25 to +4.75) and 2.67 over the matched control (+0.75
to +4.58). Structure gains 2.58 over the control (+0.75 to +4.50).
Structure versus Soft is −0.08 (−1.50 to +1.25). The corrected 344k
gains 15.08 over V0 (+11.83 to +18.42). The intervals are exploratory.
We added the matched control and Soft routes after a first comparison,
reused the test cases and examined multiple variants.

## 2. Partial answers and error estimates

Retain the [hierarchical joint model and field checks](stream-results.md#routing-and-abstention).
Fit an additional logistic field model on validation with workflow,
field position, their interactions, marginal confidence, field-specific
slopes, confidence of other fields, joint mass and marginal dispersion.
A field below the selected confidence threshold returns the sentinel
`-1`. The joint acceptance flag stays separate.

For the partial policy, a dossier is accepted if it returns at least
one field and fails if **any** returned field is wrong. Count each
dossier once on the risk split. Correct the one-sided exact binomial
bound across 0.80, 0.90, 0.95 and 0.99 for each frozen policy.
With zero errors this needs at least 86 accepted dossiers. The older
per-field check, corrected over five fields as well, needs 117 per
field. The 100 risk dossiers cannot support the latter.

The lowest partial upper bound was 12.43% with zero errors in 33
accepted cases for Structure to 344k, seed 29, threshold 0.90. The
lowest calibrated joint bound was 69.15% with three errors in ten.
Raw, calibrated, auxiliary, field and partial tests all failed.
**Certified coverage is zero. Conditional error is undefined.**
The following 0.95 cutoff is diagnostic only. Field counts use 6,000
repeated field predictions, dossier counts use 1,200 predictions.

| Model | Hierarchical field Brier | New field Brier | Fields returned | Wrong fields | Dossiers with output | Dossiers with error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0.2293 | 0.2294 | 0 | 0 | 0 | 0 |
| Conditional E5 | 0.2090 | 0.2083 | 320 | 26 | 267 | 23 |
| 344k correction | 0.2149 | 0.2152 | 257 | 24 | 206 | 22 |
| Standalone compact | 0.2312 | 0.2315 | 141 | 14 | 116 | 14 |
| Compact control | 0.2269 | 0.2283 | 77 | 10 | 77 | 10 |
| Soft | 0.2218 | 0.2233 | 102 | 6 | 80 | 5 |
| Pairs | 0.2210 | 0.2229 | 82 | 10 | 67 | 7 |
| Structure | 0.2200 | 0.2220 | 75 | 8 | 61 | 5 |
| Soft to 344k capped | 0.2214 | 0.2223 | 98 | 5 | 72 | 4 |
| Structure to 344k | 0.2230 | 0.2250 | 155 | 17 | 120 | 14 |

Soft would return 102 fields across 80 dossiers, with errors on
five dossiers. Its six mistakes include four on the third field.
The extra features do not improve average field Brier for the new
compacts. The separate calibrated joint Brier limit remains V0 plus
0.01, or 0.0490. Absolute Brier depends on the base rate of success.
V0 has low exact accuracy, and its low Brier alone gives no authority
to execute decisions.

## 3. Multilingual temporal memory

Use the [parsed temporal clauses](branch-results.md#open-temporal-relations)
and a training glossary of 115 operators and 12 uncertain phrases in
English, French and Spanish. Encode phrases with cached multilingual E5.
Fit a 64-dimensional projection for 160 updates with supervised
contrastive loss and five learned class centers. Reject uncertain
predictions and score gaps below 0.15. An agreement variant also
requires ridge to predict the same relation.

After observing false acceptances, add a stricter support check.
The nearest relation must agree and its similarity gap must exceed
every error gap for that predicted class on leave-one-out training
queries and uncertain training phrases. Thresholds use the glossary
alone. Evaluate 11 held-out operators, 12 additional operators and 24
new probes, disjoint from training. Counts below cover 47 phrases
repeated across three seeds. All methods also reject three ambiguous
phrases and twelve explicit compounds per seed.

| Method | Correct / 141 | Wrong | Rejected | 344k conflicts accepted / 4,992 | 344k retrospective accepts / 768 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nearest neighbor | 90 | 3 | 48 | 0 | 0 |
| Ridge | 114 | 15 | 12 | 128 | 128 |
| Contrastive | 109 | 16 | 16 | 128 | 128 |
| Contrastive and ridge | 109 | 15 | 17 | 128 | 128 |
| Contrastive with local support | 81 | 3 | 57 | 0 | 0 |

The contrastive model and ridge both read “en parallèle” as a past
state. The resulting 128 unsafe accepts occur on seed 29 before the
host veto. Local support removes them but also removes every accepted
retrospective decision. Nearest neighbor alone recovers more phrases
at the same error count. The host blocks all tested conflicts. Keep
that independent check. These small, partly reused probes do not
establish open-language safety.

On the nine plan views the original 344k encoder gets 75.56% optimal
plans, the standalone compact 52.75%, Soft 54.84% and Structure 55.05%.
The resolver choice leaves those percentages unchanged. All three
compact encoders have zero pre-host conflict and retrospective accepts.
These tests use the shared planning memory and the named encoders.
The official test runs separately.

## 4. Conditional computation

Fit a ridge model on validation to predict the utility gain from
running the corrected 344k. Utility averages all-five success and
mean field accuracy. Inputs are the workflow, compact top mass, five
marginals, their minimum and their mean. Execute the compact first.
Run a second graph only when the predicted gain reaches 0.02. The
capped version additionally requires at least the fourth-highest
validation gain and allows four calls in any rolling 100 requests.
Reset the stream after warmup and at split boundaries. No test label
or future request enters the routing decision.

| First model and refinement | 344k calls / 1,200 | Fixed | Lost | Net | Expected net at random | Live p99 ms | Refined p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standalone to 344k | 564 | 72 | 37 | 35 | +33.7 | 2.135 | 1.964 |
| Standalone to 344k capped | 13 | 1 | 0 | 1 | +0.8 | 1.259 | 1.679 |
| Soft to 344k | 450 | 50 | 41 | 9 | +13.0 | 2.216 | 2.045 |
| Soft to 344k capped | 24 | 2 | 4 | -2 | +0.8 | 1.279 | 1.685 |
| Structure to 344k | 512 | 55 | 37 | 18 | +14.0 | 2.116 | 1.968 |
| Structure to 344k capped | 20 | 1 | 3 | -2 | +0.7 | 1.264 | 1.502 |

For uniform random routing with the same number of calls per seed,
the expected net change in exact hits is the call fraction multiplied
by the difference between the two whole-model hit counts. This
diagnostic uses no additional training. Timings are means of the
first replay per-seed percentiles. Refined p95 covers both passes
on requests routed to 344k. Capped estimates involve few samples.

Structure sends 42.67% of cases to 344k and gains 1.50 points
(−0.17 to +3.08) over Structure alone. The extra computation exceeds
the latency budget in both full replays. The capped variant loses
two hits. Soft routing gains nine hits against 13 expected at random.
The learned gain has yet to demonstrate a reliable advantage.

## Future context and process transfer

On the separate February loan diagnostic, forecast one pair at a
time. Encode the predicted pair, slide the window and forecast again
without supplying true future events. Score the three consecutive
pairs on 1,195, 1,078 and 917 cases per seed. The last column requires
all three correct predictions on the 917 complete cases. The 344k
reference uses its original forecaster. Differential correction acts
only on the five-field decision head.

| Forecaster | Pair 1 % | Pair 2 % | Pair 3 % | All six events % |
| --- | ---: | ---: | ---: | ---: |
| 344k greedy | 75.06 | 62.55 | 34.53 | 29.37 |
| Standalone compact | 72.08 | 50.19 | 30.72 | 22.65 |
| Compact control | 76.07 | 62.65 | 34.68 | 28.90 |
| Soft | 76.12 | 62.74 | 34.68 | 28.90 |
| Pairs | 76.04 | 62.71 | 34.68 | 28.90 |
| Structure | 75.79 | 62.71 | 34.68 | 29.15 |

Most of the change in complete trajectories already occurs in the
continued control. Structure recovers another 0.25 points. This small
difference does not establish a benefit from hidden-state matching.

For [four chronological cohorts](branch-results.md#transfer-across-processes)
fit a fresh readout per process for 320 steps of 96 cases with the
encoder and future predictor frozen. Predict the activity pair within
48 hours, including empty slots. The test sizes are 1,403 loans,
1,215 international trips, 2,422 domestic trips and 1,692 payments.
Use the earlier calibration and risk cohorts and correct for four
processes and four cutoffs per predictor.

| Features | Loans % | International % | Domestic % | Payments % | Loans coverage % | Loan errors / accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 72.32 | 50.78 | 56.73 | 56.19 | 49.94 | 9 / 2,102 |
| One-hot | 75.62 | 53.53 | 57.29 | 56.13 | 53.79 | 3 / 2,264 |
| E5 | 74.89 | 52.15 | 54.86 | 56.23 | 52.58 | 1 / 2,213 |
| 344k greedy | 75.41 | 52.84 | 55.42 | 55.93 | 53.60 | 0 / 2,256 |
| Standalone compact | 75.48 | 52.84 | 55.17 | 55.93 | 53.67 | 0 / 2,259 |
| Compact control | 75.53 | 53.11 | 57.31 | 55.95 | 53.88 | 1 / 2,268 |
| Soft | 75.46 | 52.89 | 57.25 | 55.85 | 53.41 | 0 / 2,248 |
| Pairs | 75.53 | 52.95 | 57.28 | 55.00 | 53.84 | 0 / 2,266 |
| Structure | 75.46 | 52.98 | 57.31 | 55.97 | 53.86 | 0 / 2,267 |

Only the loans qualify. Structure accepts 2,267 repeated forecasts
including 345 empty pairs and makes no observed errors. The test
contains only 1,403 distinct loan cases. This result cannot qualify
the official five-field task. One-hot features retain the highest
unconditional accuracy on loans and international travel.

## Reproduction

Prepare the [previous checkpoints and datasets](branch-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2.
Run the following sequentially on CUDA. Checkpoints, JSON policies,
data and raw logs stay in the ignored runs directory. The optional
comparison reports the field-enabled measurement first and then the
previous joint-only measurement for each seed.

```sh
python scripts/relay_fit.py data/typed_decisions
python scripts/relay_official.py data/typed_decisions
python scripts/relay_official.py data/typed_decisions --replay
python scripts/relay_official.py data/typed_decisions --replay
python scripts/relay_official.py data/typed_decisions --replay --compare-joint
python scripts/relay_official.py data/typed_decisions --replay --compare-joint
python scripts/relay_memory.py
python scripts/relay_transfer.py data/typed_decisions
pytest -q tests/test_relay.py
```
