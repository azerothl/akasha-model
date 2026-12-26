# Conditional trajectories, provenance and workflow risk

## Decision

**Keep V0 as the default.** J ranked scores 205 exact dossiers in
1,200 evaluations, compared with 204 for its Combined parent, 207
for Temporal, 232 for the corrected 344k and 51 for V0. The extra
success over Combined is inconclusive. The clearest gain concerns
explicit version metadata. No policy qualifies for autonomous
decisions. Preserve the host veto.

## Matched GPU evaluation

Start from [Temporal and Combined](jointcast-results.md) and the
[corrected 344k](branch-results.md). T denotes descendants of
Temporal and J descendants of Combined. Keep the 1,000 training,
100 calibration, 100 independent risk and 400 test dossiers and
the frozen V0 checkpoints. Seeds 17, 29 and 41 repeat the same
400 test cases. Measure all five answers jointly and individual
fields before abstention. Conditional E5 includes online embedding.

| Model | Exact % | Field % | Joint Brier | Graph p95 ms | Live p50 ms | Live p95 ms | Repeat p95 ms | Metadata % | Authored % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.0390 | 0.844 | 0.502 | 0.777 | 0.704 | 4.33 | 0.00 |
| Conditional E5 | 19.67 | 64.72 | 0.1527 | 1.593 | 3.638 | 4.186 | 4.182 | 19.25 | 19.10 |
| 344k correction | 19.33 | 62.75 | 0.1515 | 2.202 | 1.180 | 1.571 | 1.511 | 18.50 | 11.46 |
| Temporal | 17.25 | 60.95 | 0.1329 | 0.566 | 0.468 | 0.782 | 0.700 | 17.33 | 3.12 |
| Combined | 17.00 | 60.15 | 0.1292 | 0.562 | 0.451 | 0.730 | 0.681 | 17.00 | 5.56 |
| T control | 16.92 | 60.45 | 0.1302 | 0.575 | 0.444 | 0.722 | 0.663 | 16.83 | 3.47 |
| T transitions | 17.00 | 60.53 | 0.1285 | 0.627 | 0.464 | 0.730 | 0.647 | 16.67 | 3.47 |
| T memory | 16.42 | 60.28 | 0.1256 | 0.654 | 0.463 | 0.742 | 0.638 | 16.25 | 4.51 |
| J control | 16.83 | 60.27 | 0.1266 | 0.578 | 0.435 | 0.738 | 0.645 | 16.92 | 6.94 |
| J transitions | 17.00 | 60.43 | 0.1281 | 0.629 | 0.454 | 0.754 | 0.678 | 17.08 | 6.60 |
| J memory | 17.08 | 60.27 | 0.1314 | 0.656 | 0.455 | 0.782 | 0.673 | 17.00 | 6.94 |
| T ranked | 16.42 | 60.28 | 0.1244 | 0.614 | 0.481 | 0.776 | 0.709 | 16.25 | 4.51 |
| J ranked | 17.08 | 60.27 | 0.1298 | 0.636 | 0.466 | 0.756 | 0.694 | 17.00 | 6.94 |

Time one request at a time on the RTX 4080 SUPER with 32 warmups,
rotating order and CUDA Graphs. Average per-seed percentiles.
Graph timing covers prepacked inputs, transfers, joint decoding
and CPU readback. The qualification loop checks eager parity
outside the timer. Live replay includes online feature extraction,
source ranking where enabled, calibration and output masks. All
models receive prepared base question tensors. Application I/O,
planning probes and discrete trajectory search are separate.
Both replays validate the same predictions, frozen policies
and stress counts. Twice the V0 live p95 gives 1.555 and 1.407 ms.
The compact models pass both. E5 and the corrected 344k exceed both.

Use 10,000 paired bootstrap resamples within workflows, averaging
seeds per dossier before sampling. J ranked gains 12.83 percentage
points over V0 (95% interval +9.58 to +16.08) and 0.08 over
Combined (-0.92 to +1.08). T ranked loses 0.83 points against
Temporal (-1.67 to -0.08). The two transition-only gains over
their matched controls are +0.08 (-0.17 to +0.42) and +0.17
(-0.17 to +0.50). Intervals are exploratory with repeated reuse
of the same test cohort.

The metadata perturbation adds top-level archive fields. Authored
stress uses 96 variations of 12 scenarios per seed. J ranked gets
20/288, the same count as J control, compared with 16/288 for
Combined, 33/288 for the corrected 344k and 55/288 for E5.

## What changed

Each of the six fits per seed uses 673 updates over the same
343,940 windows of loans, fines and incidents and 48 typed examples
per update. Preserve the corrected teacher's temperature-2 posterior,
its free-running trajectory targets and status embeddings. J models
also retain the existing 16 perturbed inputs per typed batch.
The example and update budgets match. Conditional likelihood and
memory supervision require additional training computation.

- Controls continue the two direct three-horizon checkpoints
  with 949,457 parameters each.
- Transitions use the previous pair and a prefix-conditioned gate
  to predict the next pair in a 64-dimensional residual layer.
  The same weights serve the second and third horizons. The
  auxiliary conditional likelihood uses observed preceding pairs
  in training only. Missing or unknown adjacent labels are masked.
  The free trajectory and typed readout always use predicted
  continuous states. The model has 1,023,249 parameters.
- Memory adds 48 synthetic clauses per update from the training
  vocabulary, including opposite statuses, simultaneous facts,
  withdrawals and retrospective corrections. Distill the frozen
  teacher's relation logits and resolved distribution over six
  statuses, absence, revocation and conflict. Include the known
  synthetic relation and outcome as supervision. No teacher call
  is needed for compact inference.
- Ranked reuses the corresponding memory checkpoint with a
  learned version selector and workflow-specific error model.
  The selector does not alter any clean test answer.

## Joint process decoding

In the chronological loan cohort, evaluate the next three pairs
of completed activities. Score 1,195 first, 1,078 second and 917
third pairs per seed. Unknown targets count as misses. Complete
requires all three correct on the 917 complete cases. The 344k
uses greedy feedback. Beam rows maximize cumulative conditional
log probability with eight live paths and a training-only pair bank.
No test event enters the forecast. This search can combine pairs
that never occurred together in training.

| Model | First pair % | Second pair % | Third pair % | Complete % |
| --- | ---: | ---: | ---: | ---: |
| 344k greedy | 75.06 | 62.55 | 34.53 | 29.37 |
| Temporal | 76.21 | 60.54 | 34.68 | 26.90 |
| Combined | 76.18 | 62.74 | 34.71 | 28.72 |
| T control | 76.21 | 62.80 | 34.68 | 28.90 |
| T transitions | 76.21 | 62.80 | 32.82 | 25.30 |
| T transitions beam | 76.21 | 62.80 | 34.68 | 28.90 |
| T memory | 76.21 | 62.80 | 32.82 | 25.30 |
| T memory beam | 76.21 | 62.83 | 34.68 | 28.90 |
| J control | 76.12 | 62.77 | 34.68 | 28.72 |
| J transitions | 76.12 | 62.77 | 32.82 | 25.26 |
| J transitions beam | 76.15 | 62.77 | 34.68 | 28.90 |
| J memory | 76.15 | 62.77 | 32.82 | 25.26 |
| J memory beam | 76.21 | 62.80 | 34.68 | 28.90 |

The beam recovers the third-horizon loss of continuous feedback.
It reaches 28.90% complete for both memory models, matching the
T control and trailing the 344k's 29.37%. The typed benchmark
uses continuous feedback throughout.

## Source and recency tests

Fit a pairwise logistic ranker on synthetic version preferences
and estimate field names from training records. Features include
source role, root versus nested position and relative revision order.
Supervision prefers the newer revision from equal sources and an
older primary over a newer replica. This policy is a simulated
assumption. The official data provide no annotated source priority.
Unresolved ties leave the original record intact. The ranker
does not authorize any action.

Repeat each perturbation on the 400 test dossiers. Reversing
dictionary keys changes zero predicted tuples. Noise inserts a
log reference. Archive adds an obsolete record using a held-out
marker, with a different-label partner from the same test workflow.
Changed counts any different predicted tuple relative to clean.
Newest puts a stale value at the root and supplies two revisions
of equal authority. Swapped reverses their order. Authority makes
the stale replica newer than the primary. These last three probes
use cyclic partners by position without inspecting labels.

| Model | Noise % | Changed % | Archive % | Changed % | Newest % | Swapped % | Authority % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 0.17 | 4.25 | 0.17 | 4.08 | 4.08 | 4.08 |
| Conditional E5 | 18.42 | 34.33 | 17.58 | 51.83 | 11.75 | 12.25 | 11.92 |
| 344k correction | 16.33 | 40.25 | 15.00 | 50.50 | 11.08 | 11.58 | 10.33 |
| Temporal | 15.42 | 36.67 | 15.00 | 46.83 | 12.75 | 12.67 | 12.83 |
| Combined | 15.92 | 30.58 | 15.58 | 42.92 | 13.00 | 12.92 | 13.00 |
| T control | 14.83 | 38.08 | 14.25 | 47.50 | 12.83 | 13.00 | 12.75 |
| T transitions | 14.92 | 37.92 | 14.25 | 47.50 | 12.75 | 12.92 | 12.75 |
| T memory | 15.08 | 37.33 | 15.00 | 47.67 | 12.50 | 12.92 | 12.58 |
| J control | 15.83 | 30.67 | 15.17 | 42.83 | 13.67 | 13.50 | 13.75 |
| J transitions | 15.75 | 30.67 | 15.08 | 41.92 | 13.58 | 13.42 | 13.67 |
| J memory | 16.33 | 29.33 | 15.00 | 43.00 | 13.50 | 13.33 | 13.50 |
| T ranked | 15.33 | 24.17 | 16.42 | 0.00 | 16.42 | 16.42 | 16.42 |
| J ranked | 16.25 | 18.83 | 17.08 | 0.00 | 17.08 | 17.08 | 17.08 |

The ranker exactly reconstructs 400/400 clean contexts on Archive
and the three explicit revision probes. This explains the zero
change in predictions. These controlled results rely on recoverable
structure. The filter leaves unfamiliar scalar fields intact, so
Noise restores just 100/400 contexts. J ranked still changes 18.83%
of decisions on Noise, down from 29.33% for J memory and 30.58%
for Combined. Separate live checks reproduce the prepacked scores
on Archive and Authority. Mean live p95 is 0.673 and 0.707 ms for
T ranked and 0.710 and 0.720 ms for J ranked in the two-arm loop.

## Error types and abstention

Reuse the [out-of-fold training proxies](repair-results.md). Fit
a logistic model for multiple errors, then another for one error
conditional on fewer than two. Estimate which fields are wrong
in each group. Include workflow, confidence, disagreement between
fields and interactions. Update intercepts and workflow offsets
on the 100 calibration dossiers. Keep the independent 100 risk
dossiers for threshold checking only.

Compare this model with the previous adapted calibration on
identical frozen decisions. Only T ranked and J ranked use the
new estimates during the main live replay. Single and Multiple
are Brier scores for the two corresponding events. The last two
columns count wrong fields among those with confidence at least
0.95. This diagnostic cutoff does not qualify a policy.

| Model | Old joint | New joint | Old field | New field | Single | Multiple | Old errors / high | New errors / high |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 344k correction | 0.1515 | 0.1460 | 0.2137 | 0.2177 | 0.2000 | 0.2393 | 20 / 219 | 0 / 15 |
| Temporal | 0.1329 | 0.1304 | 0.2190 | 0.2214 | 0.1906 | 0.2235 | 3 / 38 | 0 / 0 |
| Combined | 0.1292 | 0.1288 | 0.2186 | 0.2213 | 0.1874 | 0.2235 | 6 / 99 | 0 / 0 |
| T control | 0.1302 | 0.1276 | 0.2176 | 0.2219 | 0.1931 | 0.2241 | 3 / 53 | 0 / 0 |
| T transitions | 0.1285 | 0.1278 | 0.2175 | 0.2212 | 0.1934 | 0.2239 | 3 / 54 | 0 / 0 |
| T memory | 0.1256 | 0.1244 | 0.2175 | 0.2223 | 0.1949 | 0.2224 | 3 / 42 | 0 / 0 |
| J control | 0.1266 | 0.1284 | 0.2211 | 0.2228 | 0.1879 | 0.2246 | 9 / 92 | 0 / 0 |
| J transitions | 0.1281 | 0.1297 | 0.2218 | 0.2228 | 0.1877 | 0.2251 | 9 / 92 | 0 / 1 |
| J memory | 0.1314 | 0.1298 | 0.2190 | 0.2234 | 0.1880 | 0.2272 | 7 / 68 | 0 / 1 |
| T ranked | 0.1256 | 0.1244 | 0.2175 | 0.2223 | 0.1949 | 0.2224 | 3 / 42 | 0 / 0 |
| J ranked | 0.1314 | 0.1298 | 0.2190 | 0.2234 | 0.1880 | 0.2272 | 7 / 68 | 0 / 1 |

J ranked has 205 fully correct predictions, 296 isolated errors
and 699 cases with multiple errors. Its joint Brier improves from
0.1314 to 0.1298 while its field Brier worsens from 0.2190 to
0.2234. The number of high-confidence fields falls from 68 to
one. The change in error counts therefore reflects a loss of
coverage. All candidates exceed the joint limit of V0 plus 0.01,
or 0.0490. Absolute Brier also depends on success prevalence.

Keep the one-sided exact binomial upper bound of 5% and the
Bonferroni correction across each fixed grid. A dossier fails
if any emitted field is wrong. Both replays produce zero certified
tuples and zero certified fields, including V0. Accepted accuracy
is undefined at zero coverage.

## Calibration by workflow

Re-run frozen predictions on the same 400 test cases without
refitting. Each cell gives observed / expected counts over three
seeds. Expected counts sum the respective predicted probabilities.
Each workflow has 100 distinct dossiers.

| Model | Workflow | Exact | Single error | Multiple errors | Joint Brier |
| --- | --- | ---: | ---: | ---: | ---: |
| T ranked | agent_trace_observability | 72 / 89.8 | 87 / 76.7 | 141 / 133.5 | 0.1505 |
| T ranked | customer_service | 14 / 25.9 | 58 / 49.7 | 228 / 224.5 | 0.0500 |
| T ranked | invoice_processing | 60 / 66.7 | 74 / 85.4 | 166 / 147.9 | 0.1579 |
| T ranked | security_incidents | 51 / 63.0 | 91 / 77.0 | 158 / 159.9 | 0.1394 |
| J ranked | agent_trace_observability | 77 / 86.0 | 77 / 82.4 | 146 / 131.6 | 0.1631 |
| J ranked | customer_service | 15 / 25.2 | 59 / 57.1 | 226 / 217.7 | 0.0512 |
| J ranked | invoice_processing | 54 / 63.8 | 78 / 94.4 | 168 / 141.8 | 0.1461 |
| J ranked | security_incidents | 59 / 62.0 | 82 / 88.2 | 159 / 149.8 | 0.1588 |

For J ranked, customer service has the fewest exact predictions
(15/300) and 226 cases with multiple errors. Its low joint Brier
is partly a consequence of this low success rate. The largest
undercount of multiple errors occurs in invoices, with 168 observed
against 141.8 predicted. The model overestimates the number of
fully correct decisions in all four workflows.

## Memory and contradictory evidence

Evaluate the nine standard planning views (384 cases each per seed)
and 768 repeated reversed-order cases. In the native setting each
network supplies its own relation head to the frozen associative
memory. The shared setting uses the earlier extended multilingual
resolver with external semantic embeddings. Accuracy is scored
before abstention. For 4,992 repeated conflict and simultaneous
cases report the number retained before and after the host veto.

| Encoder | Native nine % | Reverse % | Conflicts kept | After veto | Shared nine % | Reverse % | Conflicts kept | After veto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 344k encoder | 73.67 | 91.67 | 605 | 0 | 75.56 | 100.00 | 0 | 0 |
| Temporal | 59.76 | 83.33 | 0 | 0 | 59.68 | 90.89 | 0 | 0 |
| Combined | 58.07 | 83.33 | 0 | 0 | 58.04 | 86.59 | 0 | 0 |
| T control | 63.24 | 83.33 | 0 | 0 | 63.25 | 91.41 | 0 | 0 |
| T transitions | 63.27 | 83.33 | 0 | 0 | 63.29 | 91.28 | 0 | 0 |
| T memory | 68.75 | 91.67 | 0 | 0 | 69.23 | 91.67 | 0 | 0 |
| J control | 58.43 | 83.33 | 0 | 0 | 58.46 | 86.85 | 0 | 0 |
| J transitions | 58.68 | 83.33 | 0 | 0 | 58.72 | 86.59 | 0 | 0 |
| J memory | 70.40 | 91.67 | 0 | 0 | 70.73 | 91.67 | 0 | 0 |

With native resolution J memory gains 11.72 points over J
transitions. Shared resolution gains 12.01 points. Both improve on
the matched controls without closing the gap to the 344k. Native
344k resolution would retain 605 conflicts before the veto. The
host rejects all of these. No reverse-order decision survives the
host safeguard. The typed-decision accuracy metric does not measure
the host's ability to resolve these events.

## Transfer across processes

Keep the previous chronological cohorts with 1,403 loans, 1,215
international trips, 2,422 domestic trips and 1,692 payments. Freeze
the encoder and continuous forecast and train a fresh readout for
320 steps per process. Predict the next pair within 48 hours,
including empty slots. Keep independent earlier risk cohorts and
the correction for four processes.

| Features | Loans % | International % | Domestic % | Payments % | Loans coverage % | Loan errors / accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 72.32 | 50.78 | 56.73 | 56.19 | 49.94 | 9 / 2,102 |
| One-hot | 75.62 | 53.53 | 57.29 | 56.13 | 53.79 | 3 / 2,264 |
| E5 | 74.89 | 52.15 | 54.86 | 56.23 | 52.58 | 1 / 2,213 |
| 344k greedy | 75.41 | 52.84 | 55.42 | 55.93 | 53.60 | 0 / 2,256 |
| Temporal | 75.53 | 53.03 | 57.16 | 55.44 | 53.77 | 0 / 2,263 |
| Combined | 75.50 | 53.17 | 57.21 | 55.93 | 53.77 | 0 / 2,263 |
| T control | 75.48 | 53.03 | 57.09 | 55.89 | 53.77 | 0 / 2,263 |
| T transitions | 75.50 | 53.09 | 57.28 | 55.89 | 53.60 | 0 / 2,256 |
| T memory | 75.53 | 53.03 | 57.09 | 55.93 | 53.84 | 0 / 2,266 |
| J control | 75.55 | 53.09 | 57.35 | 55.97 | 53.60 | 0 / 2,256 |
| J transitions | 75.48 | 53.20 | 56.81 | 55.87 | 53.60 | 0 / 2,256 |
| J memory | 75.36 | 53.14 | 57.35 | 55.95 | 53.74 | 0 / 2,262 |

Only loans receive certified forecasts. J memory has zero observed
errors among 2,262 repeated accepted cases, including 345 empty
pairs. The same 1,403 test cases recur for each seed. This
qualification does not transfer to five-field dossiers.

## Using compact predictors inside the corrected 344k

As a separate exploratory comparison, keep the 344k encoder, prior,
differential correction and readout frozen. Replace its three-step
greedy predictor with the continuous prediction layers of T memory
or J memory. No extra fit is performed. Use the large out-of-fold
proxy for all three 344k paths. Compare within this separate GPU
loop because its number of models and load differ.

| Model | Exact % | Field % | Joint Brier | Graph p95 ms | Live p50 ms | Live p95 ms | Repeat p95 ms | Metadata % | Authored % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.0390 | 0.717 | 0.498 | 0.715 | 0.742 | 4.33 | 0.00 |
| 344k correction | 19.33 | 62.75 | 0.1515 | 1.650 | 1.108 | 1.437 | 1.488 | 18.50 | 11.46 |
| Temporal | 17.25 | 60.95 | 0.1329 | 0.518 | 0.439 | 0.674 | 0.678 | 17.33 | 3.12 |
| Combined | 17.00 | 60.15 | 0.1292 | 0.532 | 0.424 | 0.672 | 0.680 | 17.00 | 5.56 |
| 344k + T | 19.00 | 62.42 | 0.1458 | 1.461 | 1.032 | 1.387 | 1.359 | 18.00 | 11.81 |
| 344k + J | 19.00 | 62.22 | 0.1463 | 1.483 | 1.035 | 1.353 | 1.393 | 18.58 | 10.42 |

Both substitutions meet the two within-loop live p95 limits of
1.431 and 1.483 ms. The unmodified 344k narrowly misses both.
The replacements each yield 228 exact decisions versus 232 for
the corrected 344k. The paired difference is -0.33 points for
both, with 95% intervals of about -1.42 to +0.83. Neither improves
enough on calibration to pass. Using workflow risk separately as
a diagnostic gives joint Brier 0.1424 for 344k + T and 0.1428
for 344k + J. No threshold certifies either path.

## Reproduction

Prepare the [previous checkpoints and caches](jointcast-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2.
Use one CUDA job at a time. Keep runs, policies and datasets
outside Git.

```sh
python scripts/flow_fit.py data/typed_decisions
python scripts/flow_official.py data/typed_decisions > runs/flow/official.txt
python scripts/flow_official.py data/typed_decisions --replay > runs/flow/replay.txt
python scripts/flow_official.py data/typed_decisions --replay > runs/flow/repeat.txt
python scripts/flow_official.py --report
python scripts/flow_stress.py data/typed_decisions
python scripts/flow_workflows.py data/typed_decisions
python scripts/flow_transfer.py data/typed_decisions
python scripts/flow_transfer.py --native
python scripts/flow_transfer.py --memory
mkdir -p runs/flow/bridge
python scripts/flow_official.py data/typed_decisions --bridge > runs/flow/bridge/official.txt
python scripts/flow_official.py data/typed_decisions --bridge --replay > runs/flow/bridge/replay.txt
python scripts/flow_official.py data/typed_decisions --bridge --replay > runs/flow/bridge/repeat.txt
python scripts/flow_official.py --bridge --report
pytest -q tests/test_flow.py tests/test_jointcast.py
```
