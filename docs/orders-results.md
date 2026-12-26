# Order averaging, associative memory and temporal risk

Retain V0 as the default. Keep the previous conditional model as the
experimental reference for official dossiers. The separate business
simulator benefits from associative memory, subject to encoder latency,
a limited grammar and coverage gaps.

## Official CUDA comparison

Use the [previous protocol](regret-results.md) on an RTX 4080 SUPER with
seeds 17, 29 and 41. Preserve 1,000 training, 100 validation, 100 risk
and 400 test cases. Average single-request percentiles across seeds after
32 warmups. Rotate graph order, check every prediction against eager
execution and include input copies and CPU readback. Exclude input
packing and graph capture.

Fine-tune the previous conditional checkpoint for 160 additional updates
per schema. Randomize the order of the five fields separately for every
training sample. Preserve field identities and the original evidence.
At inference, combine conditional log scores over all 120 orders. Each
field has only 16 possible predecessor sets. For a particular set of
size k its weight is 1 / (5 × C(4,k)). The sum of learned predecessor
embeddings is independent of their internal order, so this is exact.
Unit tests compare the compressed computation with enumeration and
reindex the decoder fields with their identities. This does not imply
that the upstream text encoder is invariant to arbitrary input edits.

Select the correction strength on validation log loss. Fit regularized
logistic confidence on validation using a shared slope and workflow
intercepts. Inputs include top mass, margin, training count of the
winning tuple, mass on unseen tuples and interactions with support.
The separate risk split alone decides qualification.

| Model | Exact % | Field % | Median ms | p95 ms | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.355 | 0.578 | 0.0406 |
| Joint NCM | 15.75 | 60.47 | 0.562 | 0.775 | 0.1235 |
| Transition | 15.42 | 60.32 | 0.606 | 0.839 | 0.1479 |
| Split compact | 14.42 | 60.72 | 0.599 | 0.810 | 0.1116 |
| Previous conditional | 16.75 | 59.65 | 0.611 | 0.843 | 0.1294 |
| All orders | 16.17 | 58.78 | 0.645 | 0.866 | 0.1245 |
| All orders with domain calibration | 16.17 | 58.78 | 0.666 | 0.873 | 0.1284 |
| Validation-selected route | 15.08 | 59.38 | 0.621 | 0.852 | 0.1267 |

Calibration worsened Brier on the same decisions. Brier also reflects
base accuracy across different predictors. At threshold 0.5 the domain
model kept 0, 5 and 7 risk cases with 0, 0 and 3 errors. No predictor
including V0 qualifies on the fixed 0, 0.1, 0.25, 0.5 grid under the
corrected one-sided 5% bound. Certified coverage is zero.

All orders scored 69/65/60 versus 69/70/62 for the previous conditional
checkpoint. There were 28 gains and 35 losses across seed repeats. The
paired 95% bootstrap interval for the difference spans −1.92 to +0.83
percentage points (10,000 resamples within workflows, averaging seeds
per dossier first). Adding archival metadata yielded 15.67% versus
16.58%. The 96 authored stress cases yielded 11.46% versus 13.19%.
These comparisons reuse test suites across research iterations.

## Offline trajectories

The business experiment starts from the stable memory and regret
checkpoint. It does not feed simulated outcomes into official scoring.

* Retain the 48 frozen native entries. Retrieve by cosine similarity
  against 132 training phrases embedded with frozen multilingual E5.
  Combine the closest match per class with a learned six-class head.
  Use the native representation as a fallback for ambiguous static
  statements. The memory contains six status meanings.
* Fit a relation classifier on 31 connectors. A controlled parser
  supplies two observations and the connector. It knows the boundaries
  of the test connectors, whose labels are excluded from training.
  The classifier weights four explicit operations, selecting the latest
  status, combining simultaneous claims, inverting a withdrawn binary
  state or retaining the first status for a retrospective clause.
  Revocation is a synthetic binary inversion. Real consent changes
  require authoritative host state.
* Fit a separate logistic risk model on 2,816 generated cases across
  four calibration workflows. Use the regret estimate, exact match
  fraction, similarity, class margin, native agreement, event and
  contradiction evidence. Include difficult and unrelated vocabulary.
  Retain the host veto and reject unknown flags. The operating point
  of 0.05 is experimental. Only the official experiment fits per-domain
  offsets. No test workflow labels enter calibration.

### Two-action plans before abstention

Each of the nine existing views repeats 384 cases per seed. The simulator
has eight underlying flag combinations with shuffled clauses and identifiers.
Results are diagnostic. E5 adds pretrained knowledge and the new parser
adds structure, so the improvement cannot be attributed to memory alone.
The retrieval-only ablation uses the first event for changed statements.

| View | Regret % | Retrieval % | Temporal % | Accepted / 1152 after calibration and guard |
| --- | ---: | ---: | ---: | ---: |
| Familiar | 100 | 100 | 100 | 1152 |
| English synonyms | 32.12 | 100 | 100 | 318 |
| French paraphrases | 83.33 | 100 | 100 | 1022 |
| Spanish | 87.41 | 100 | 100 | 1148 |
| English negations | 58.33 | 100 | 100 | 922 |
| Additional English | 50.17 | 75 | 75 | 47 |
| Additional French | 33.42 | 50 | 50 | 243 |
| Additional Spanish | 63.80 | 96.18 | 96.18 | 328 |
| French corrections | 83.16 | 74.91 | 100 | 1007 |
| Mean | 65.75 | 88.45 | 91.24 | 59.67% |

Across these nine views the previous regret model accepted 1,937 of
10,368 presentations with 97 errors. Retrieval accepted 6,073 with 73
errors. Temporal inference with the old risk estimate accepted 6,146
with 27 errors. The new calibration accepted 6,187 with zero observed
errors. These are repeated synthetic observations, not an independent
risk certificate. Original V0 predicts the first action only. On
additional French it gets 42.01% versus 50% for temporal inference.
On the original French correction view it gets 51.13% versus 100%.
V0 received the previous 240 updates on four training views.

### Stress tests and adjustment after failure

Use two new workflow names, renewal and exchange, with 256 cases per
seed. Treat any accepted simultaneous contradiction as an error. On
“à la fois” the calibrator accepted 741 of 768 contradictory cases.
After this observation add a conservative rule without refitting weights.
Require at least 0.95 probability for the most likely relation whenever
an operator is present. This rule is exploratory. The original nine
views retain the same coverage.

| Probe | Optimal before guard % | Accepted before guard | Accepted after guard |
| --- | ---: | ---: | ---: |
| superseded by | 99.48 | 0 | 0 |
| rescinded | 100 | 665 | 0 |
| précédemment | 100 | 751 | 0 |
| à compter de ce jour | 100 | 640 | 640 |
| à la fois (contradiction) | undefined | 741 | 0 |

All 4,992 contradictory presentations were rejected after the guard.
This includes the original “et aussi” and four additional probes with
“concurrently”, “alongside”, “en parallèle” and “mientras tanto”.
The last four were introduced after the adjustment and had zero
acceptances even without it. The model still cannot safely automate
revocations or retrospective statements. The grammar handles at most
two observations. It assumes binary opposites and explicitly tokenizes
known separator strings. The results do not cover unrestricted text.

### Single-request latency

| p95 ms | V0 first action | Previous regret | Temporal | Temporal with abstention |
| --- | ---: | ---: | ---: | ---: |
| Familiar | 0.537 | 0.619 | 0.746 | 0.800 |
| French paraphrases | 0.529 | 0.792 | 0.892 | 0.862 |
| French corrections | 0.586 | 0.904 | 1.062 | 1.005 |

Replay checks cover every timed output. These timings assume resident
E5 vectors for individual phrases and include actual budget dispatch.
For an uncached correction request the separate E5 stage alone took
6.921 ms median and 11.090 ms p95 over 96 requests after 16 warmups,
including parsing, tokenization and GPU synchronization. Do not add two
p95 values or interpret the cached measurements as end-to-end latency.
No real action is executed.

## Reproduction

Prepare [regret checkpoints](regret-results.md#reproduction), the local
multilingual E5 snapshot and existing latent feature caches. Set the
repository on PYTHONPATH and use two OpenMP threads. Run sequentially
on CUDA. Outputs remain under runs/orders. The event benchmark reports
both unguarded and guarded counts in one run.

```sh
python scripts/orders_fit.py data/typed_decisions
python scripts/horizon_official.py data/typed_decisions --orders
python scripts/suffix_audit.py data/typed_decisions --orders
python scripts/event_fit.py
python scripts/event_bench.py
```
