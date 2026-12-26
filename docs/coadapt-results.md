# Joint NCM training, source selection and correlated errors

**Keep V0 as the default.** The 344k temporal parent solves 228 of
1,200 repeated cases, ahead of all three continuations and behind the
corrected 344k's 232. The compact head matches its parent's 205 and
recovers ten individual fields.
All six continuations meet the two latency limits. None meets the joint
Brier limit or certifies any full or partial decisions. Keep the host veto.

Joint training has a different benefit. It restores the ability of the
344k temporal model to predict three consecutive future contexts. Filtering
before both encoders also prevents stale versions from changing its answers
in two controlled probes.

## Frozen GPU comparison

Start with [the 344k temporal substitution and J ranked](flow-results.md).
V0 remains the default in [the benchmark CLI](../akasha_model/hybrid_bench.py).
The other references are conditional E5 and the corrected 344k with greedy
feedback. Repeat the same 400 held-out dossiers with seeds 17, 29 and 41.
Keep the official 1,000 training, 100 calibration and 100 independent risk
dossiers separate. Report exact five-field decisions and individual field
accuracy before abstention. Metadata and Authored measure exact accuracy
on the existing 400 noisy dossiers and 96 separately written cases per seed.

| Model | Exact % | Field % | Joint Brier | Graph p95 ms | Live p50 ms | Live p95 ms | Repeat p95 ms | Metadata % | Authored % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.0390 | 0.719 | 0.504 | 0.759 | 0.766 | 4.33 | 0.00 |
| Conditional E5 | 19.67 | 64.72 | 0.1527 | 1.235 | 3.623 | 4.166 | 4.227 | 19.25 | 19.10 |
| 344k correction | 19.33 | 62.75 | 0.1515 | 1.721 | 1.149 | 1.428 | 1.453 | 18.50 | 11.46 |
| 344k temporal | 19.00 | 62.42 | 0.1458 | 1.564 | 1.060 | 1.339 | 1.345 | 18.00 | 11.81 |
| Compact memory | 17.08 | 60.27 | 0.1298 | 0.558 | 0.487 | 0.778 | 0.786 | 17.00 | 6.94 |
| 344k head | 18.83 | 62.63 | 0.1430 | 1.606 | 1.035 | 1.322 | 1.313 | 18.42 | 11.11 |
| 344k joint | 18.58 | 62.43 | 0.1410 | 1.596 | 1.042 | 1.316 | 1.328 | 17.75 | 10.76 |
| 344k specialist | 18.67 | 62.35 | 0.1411 | 1.610 | 1.052 | 1.333 | 1.339 | 17.83 | 10.76 |
| Compact head | 17.08 | 60.43 | 0.1279 | 0.557 | 0.452 | 0.743 | 0.765 | 17.08 | 7.29 |
| Compact joint | 16.58 | 60.27 | 0.1245 | 0.558 | 0.434 | 0.749 | 0.747 | 16.67 | 9.03 |
| Compact specialist | 16.42 | 60.07 | 0.1230 | 0.590 | 0.447 | 0.747 | 0.765 | 16.50 | 8.33 |

Use a single RTX 4080 SUPER with one request at a time, rotating order,
32 warmups, CUDA Graphs and a CPU readback. Average per-seed percentiles.
The prepacked graph run checks eager equivalence outside the timer. Live
runs add native feature extraction or E5 embedding, any source selector,
calibration and output masks. Base question tensors are prepared for every
model. File parsing, application I/O, planning and beam search are separate.
Both live replays check cached predictions, calibration, accepted dossiers
and emitted fields. Their stress counts agree. Twice V0's p95 gives 1.518
and 1.531 ms. Only conditional E5 exceeds the limits. An additional
verification replay reproduced the stress and abstention counts. Its p95
was 0.808 ms for V0, 1.443 ms for the joint 344k and 0.748 ms for the
joint compact. It is excluded from the two-run comparison.

Compute 10,000 paired bootstrap resamples within workflows after averaging
the three seed differences for each dossier. The 344k temporal model gains
14.75 percentage points over V0 (95% interval +11.58 to +18.00).
The 344k joint continuation loses 0.42 points versus its temporal parent
(−1.58 to +0.67). The compact head ties its parent (−0.58 to +0.58).
The compact joint continuation loses 0.50 points (−1.17 to +0.17).
The experiment provides no clear evidence of a gain over either parent
on clean typed decisions. Repeated use of this test set across studies
also limits claims about new deployments.

## What was trained

- **344k temporal** uses the corrected large encoder, original evidence
  prior, workflow reader and differential head. Its continuous trajectory
  predictor comes from the temporal compact with memory. **Compact memory**
  starts from the combined compact with distilled memory, source ranking
  and the previous workflow risk estimator.
- **Head** updates the decision layers, including the differential correction
  when present. **Joint** also updates the encoder, first prediction,
  remaining horizons and conditional transition. **Specialist** adds a
  zero-initialized residual per workflow that mixes the three segment roles.
  The auxiliary field loss has weight 0.5 on customer service and invoices
  and 0.15 elsewhere. This comparison combines the adapter and loss change.
- Each of 18 fits starts from its parent and checks initial score parity.
  Each uses 673 updates, 343,940 windows of loans, fines and incidents,
  48 typed examples and 48 synthetic relation lessons per update. A third
  of compact typed inputs use perturbed views. Within each family the
  schedules and example budgets match. Compute and trainable capacity differ.
  The large models update 202,217, 1,224,761 and 1,397,689 parameters
  respectively. The compact models update 39,953, 1,023,249 and 1,196,177.
- Predict three future **pairs of activities** as continuous vectors.
  Supervise their likelihood, temporal differences and agreement with
  free trajectories from the original teacher. Only the auxiliary
  conditional training loss sees observed preceding pairs. Missing or
  unknown pairs are masked. Decisions use a normalized mixture of
  predicted states with weights 1, 0.5 and 0.25. Distill the teacher's
  relation and memory state, plus an equal mixture of the corrected
  teacher and the parent's temperature-2 decisions.

### Specialization by workflow

Each cell gives exact decisions out of 300 and correct fields out of
1,500. Each workflow contains 100 distinct test dossiers.

| Model | Agent traces | Customer service | Invoices | Security incidents |
| --- | ---: | ---: | ---: | ---: |
| 344k correction | 85 / 1044 | 29 / 821 | 59 / 900 | 59 / 1000 |
| 344k temporal | 83 / 1037 | 26 / 819 | 63 / 911 | 56 / 978 |
| Compact memory | 77 / 977 | 15 / 764 | 54 / 892 | 59 / 983 |
| 344k head | 81 / 1033 | 29 / 822 | 59 / 900 | 57 / 1003 |
| 344k joint | 81 / 1039 | 28 / 819 | 55 / 884 | 59 / 1004 |
| 344k specialist | 81 / 1035 | 27 / 821 | 57 / 884 | 59 / 1001 |
| Compact head | 76 / 975 | 14 / 759 | 54 / 896 | 61 / 996 |
| Compact joint | 76 / 976 | 12 / 762 | 52 / 890 | 59 / 988 |
| Compact specialist | 76 / 978 | 12 / 758 | 50 / 880 | 59 / 988 |

The 344k specialist recovers two invoices over joint training but loses
six against the temporal parent. Customer service remains difficult.
The compact specialist solves 12 of 300 customer cases versus 15 for
its parent. Keep the simpler heads for typed decisions.

## Correlated errors and abstention

Use a log-linear distribution over all 32 patterns of five binary errors.
Its sufficient statistics are the five errors and ten pair interactions.
Use tuple mass, field probabilities, workflow and workflow interactions,
with stronger shrinkage on pairs and workflow-specific coefficients.
Fit the base on the [out-of-fold proxies](repair-results.md) for the
corresponding family. Adjust global and workflow offsets on 100 calibration
dossiers. Sum pattern probabilities for each field. For partial output,
rank fields by marginal confidence and score each prefix by the probability
that every selected field is correct. The eligible set is the longest
prefix above a fixed threshold.

The first three columns compare joint Brier on identical predictions with
different calibrators. The remaining columns use the frozen live policy.
Field Brier uses individual probabilities. The 0.95 diagnostics count fields
and affected dossiers before certification. The six new policies require
joint confidence for their prefixes. Parents retain their original
calibrators and partial policies.

| Model | Adapted | Workflow | Patterns | Field Brier | Fields ≥0.95 | Wrong fields | Dossiers | With errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | — | — | — | 0.2293 | 0 | 0 | 0 | 0 |
| Conditional E5 | — | — | — | 0.2090 | 320 | 26 | 267 | 23 |
| 344k correction | 0.1515 | 0.1460 | 0.1468 | 0.2128 | 219 | 20 | 176 | 18 |
| 344k temporal | 0.1458 | 0.1424 | 0.1435 | 0.2132 | 149 | 11 | 131 | 11 |
| Compact memory | 0.1314 | 0.1298 | 0.1289 | 0.2234 | 1 | 0 | 1 | 0 |
| 344k head | 0.1424 | 0.1432 | 0.1430 | 0.2174 | 1 | 0 | 1 | 0 |
| 344k joint | 0.1411 | 0.1416 | 0.1410 | 0.2173 | 1 | 0 | 1 | 0 |
| 344k specialist | 0.1422 | 0.1414 | 0.1411 | 0.2173 | 0 | 0 | 0 | 0 |
| Compact head | 0.1326 | 0.1294 | 0.1279 | 0.2212 | 8 | 0 | 8 | 0 |
| Compact joint | 0.1278 | 0.1255 | 0.1245 | 0.2216 | 6 | 0 | 6 | 0 |
| Compact specialist | 0.1258 | 0.1240 | 0.1230 | 0.2214 | 8 | 0 | 8 | 0 |

The compact specialist improves from 0.1240 to 0.1230 on the same
decisions. Even this value exceeds the unchanged V0 + 0.01 limit of
0.0490. Absolute Brier depends on success prevalence. For perspective,
a constant equal to each seed's observed test success rate would score
0.0404 on V0, 0.1513 on the joint 344k and 0.1371 on the compact
specialist. This retrospective diagnostic never enters calibration.
On invoices the joint 344k predicts 141.1 multiple errors against 170
observed. On customer service the compact joint predicts 27.9 exact
answers against 12 observed.

The independent risk set keeps a 5% one-sided exact binomial upper limit
and Bonferroni correction across four thresholds for each frozen policy.
Full thresholds are 0, 0.1, 0.25 and 0.5. Partial thresholds are 0.8,
0.9, 0.95 and 0.99. One wrong emitted field fails the whole dossier.
Even with zero errors, at least 86 accepted risk dossiers are needed
since 1 − (0.05 / 4)^(1/n) must be at most 0.05. The new partial
policies select at most 60 of 100 at their most permissive threshold.
Every tested live policy, including V0, emits **zero certified dossiers
and zero certified fields**. Accuracy after abstention is undefined.
Never pool seeds for certification.

## Learning source roles

### Real support conversations

Use the first 80,000 rows of the public
[Customer Support on Twitter sample](https://huggingface.co/datasets/SunidhiSriram/twcs)
from the [original corpus](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter).
The downloader pins revision `b03fa0a7d338f210f7bae9ff9fdbe0f36d62a8b4`.
Keep reply chains with a known root in the sample. Split whole chains
at the 80th percentile of first timestamps. Discard 2,130 chains
crossing the cutoff. The prefix can omit later replies. Authors and
templates may recur across chains.

Fit regularized logistic regression on 54,720 messages in 14,418 training
threads. Hash unigrams and bigrams after removing handles, links, digits
and trailing caret signatures. The inbound flag provides the target.
The project stores only learned classifier weights locally. In the 4,138
later threads it classifies 12,967 of 14,319 messages correctly (90.56%).
Among 4,128 mixed threads with distinct timestamps, choosing the newest
message recovers the last inbound turn 794 times (19.23%). With roles
masked and messages shuffled, choosing the most recent inferred inbound
turn recovers 3,523 (85.34% overall, 88.27% among 3,991 selections).
This measures conversational role and recency. An inbound turn can
still contain false or obsolete information.

### Ambiguous sources in structured histories

Use the three verified XES archives already used for process transfer.
Drop missing and undefined target roles. Strip the role suffix from each
activity, ignore actor identifiers and include only strictly earlier time
steps. Group simultaneous activities without order. Train on whole cases
inside January 2017 through May 2018 and test on whole cases inside
October through December 2018 UTC. Restrict scoring to activities with
at least two different training roles. Compare the activity's modal role
to role counts conditioned on the preceding two time steps, smoothed with
ten observations from the activity distribution.

| Process | Train cases | Test cases | Ambiguous events | Activity % | With history % | Correct / selected at 0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Payments | 3,283 | 1,447 | 3,546 | 80.60 | 99.21 | 1,939 / 1,954 |
| Domestic trips | 5,315 | 2,125 | 3,327 | 70.90 | 99.61 | 960 / 960 |
| International trips | 2,890 | 428 | 2,212 | 80.02 | 96.11 | 110 / 110 |

These are separate role probes. The structured estimator is never fed
to the typed benchmark. Its 0.95 cutoff is exploratory. The authority
preference for primary over replica still comes from synthetic supervision.

### Controlled version changes and masked speakers

Use [the previous version probes](flow-results.md#source-and-recency-tests).
The first five numeric columns count changed five-field decisions relative
to clean input, out of 1,200. The last three count exact decisions on all
1,200 evaluations. Dictionary key reversal changes zero outputs.
In the speaker probe, repeat a preceding agent reply after the final
customer turn, hide all role labels and add timestamps. Permuted swaps
the last two entries while keeping timestamps fixed.

| Model | Noise Δ | Archive Δ | Newest Δ | Swapped Δ | Authority Δ | Authority exact | Masked exact | Permuted exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 2 | 2 | 152 | 148 | 151 | 49 | 51 | 51 |
| Conditional E5 | 412 | 622 | 827 | 814 | 817 | 143 | 228 | 225 |
| 344k correction | 483 | 606 | 862 | 844 | 864 | 124 | 226 | 229 |
| 344k temporal | 460 | 603 | 859 | 831 | 851 | 142 | 225 | 228 |
| Compact memory | 226 | 0 | 0 | 0 | 0 | 205 | 205 | 205 |
| 344k head | 367 | 313 | 582 | 560 | 582 | 153 | 221 | 219 |
| 344k joint | 406 | 323 | 571 | 576 | 584 | 149 | 217 | 218 |
| 344k specialist | 391 | 315 | 567 | 564 | 576 | 149 | 219 | 220 |
| Compact head | 237 | 0 | 0 | 0 | 0 | 205 | 203 | 203 |
| Compact joint | 223 | 0 | 0 | 0 | 0 | 199 | 199 | 199 |
| Compact specialist | 223 | 0 | 0 | 0 | 0 | 197 | 197 | 197 |

The live selector keeps explicit roles when supplied. For unknown roles
it uses the public classifier. Unresolved ties or incomplete timestamps leave
the selected record untouched. Untimed inputs use list order. It recovers the right last customer turn on 87/87 eligible
threads with explicit roles and 68/87 with masked roles in either order.
This does not reliably improve decisions. On the 87 modified cases per
seed, compare exact answers with the same model before and after enabling
the speaker selector. The last column times the six-model masked subset.

| Model | Explicit before / after | Masked before / after | Permuted before / after | Masked p95 ms |
| --- | ---: | ---: | ---: | ---: |
| 344k head | 24 / 26 | 20 / 20 | 23 / 18 | 1.518 |
| 344k joint | 24 / 24 | 21 / 18 | 23 / 19 | 1.505 |
| 344k specialist | 23 / 25 | 21 / 18 | 23 / 19 | 1.554 |
| Compact head | 12 / 11 | 12 / 9 | 11 / 9 | 0.960 |
| Compact joint | 12 / 9 | 12 / 9 | 9 / 9 | 0.875 |
| Compact specialist | 12 / 9 | 12 / 9 | 9 / 9 | 0.978 |

The normal replay filters the three native text segments. On the 344k,
the evidence prior still reads the original prepared tensors. A separate
GPU diagnostic filters each record once before preparing **both** branches.
It restores all 400 original contexts on Archive and Authority. All
models then reproduce their clean predictions, including the joint 344k
whose Authority changes fall from 584 to zero. This uses explicit
synthetic source cues. Early preparation is outside the live latency table.

For masked speakers, compare the public classifier with a separate control
trained on the 1,006 labeled messages of the typed training split. The local
control recovers 81/87 final requests. The following counts are exact
decisions over all 1,200 evaluations after early filtering. Only 87 of 400
dossiers per seed change in the speaker probes. Local training improves
turn selection more than it improves decisions.

| Model | Authority | Archive | Public speaker | Local speaker |
| --- | ---: | ---: | ---: | ---: |
| V0 | 51 | 51 | 51 | 51 |
| Conditional E5 | 236 | 236 | 226 | 225 |
| 344k correction | 232 | 232 | 227 | 231 |
| 344k temporal | 228 | 228 | 227 | 228 |
| Compact memory | 205 | 205 | 204 | 206 |
| 344k head | 226 | 226 | 223 | 225 |
| 344k joint | 223 | 223 | 220 | 222 |
| 344k specialist | 224 | 224 | 221 | 224 |
| Compact head | 205 | 205 | 203 | 206 |
| Compact joint | 199 | 199 | 199 | 200 |
| Compact specialist | 197 | 197 | 197 | 198 |

## Future contexts and memory

Evaluate free-running forecasts after observing the loan prefix. The
first, second and third horizons have 1,195, 1,078 and 917 cases per seed.
Unknown targets count as misses. Complete requires all three pairs correct
among the 917 complete cases. Beam uses eight paths from the training
pair bank. The typed benchmark always uses continuous feedback.

| Model | First pair % | Second pair % | Third pair % | Complete % |
| --- | ---: | ---: | ---: | ---: |
| 344k greedy | 75.06 | 62.55 | 34.53 | 29.37 |
| 344k temporal | 14.14 | 4.82 | 3.60 | 0.00 |
| 344k temporal beam | 17.21 | 14.41 | 9.92 | 0.00 |
| Compact memory | 76.15 | 62.77 | 32.82 | 25.26 |
| Compact memory beam | 76.21 | 62.80 | 34.68 | 28.90 |
| 344k head | 14.14 | 4.82 | 3.60 | 0.00 |
| 344k head beam | 17.21 | 14.41 | 9.92 | 0.00 |
| 344k joint | 73.42 | 62.34 | 27.19 | 23.95 |
| 344k joint beam | 73.44 | 61.01 | 34.17 | 28.17 |
| 344k specialist | 73.22 | 62.34 | 27.19 | 23.85 |
| 344k specialist beam | 73.22 | 60.98 | 34.17 | 28.06 |
| Compact head | 76.15 | 62.77 | 32.82 | 25.26 |
| Compact head beam | 76.21 | 62.80 | 34.68 | 28.90 |
| Compact joint | 76.15 | 62.80 | 34.68 | 28.72 |
| Compact joint beam | 76.21 | 62.80 | 34.68 | 28.90 |
| Compact specialist | 76.15 | 62.80 | 34.68 | 28.72 |
| Compact specialist beam | 76.21 | 62.80 | 34.68 | 28.90 |

Plugging the compact predictor into the frozen 344k leaves a severe
representation mismatch. The first pair has 0, 0 and 507 hits by seed.
Head training leaves the trajectory unchanged. Joint training recovers
659/2,751 complete paths and beam search raises this to 775/2,751.
The compact joint model goes from 695 to 790 complete paths with
continuous feedback. Greedy 344k still leads with 808.

For planning, keep the same nine views of 384 cases per seed and
768 repeated reversed cases. Compare each native relation head and
the shared multilingual E5 resolver. Count conflicts retained out
of 4,992 repeated contradictory or simultaneous cases before and
after the host veto. Accuracy is measured before abstention.

| Encoder | Native nine % | Reverse % | Conflicts kept | After veto | Shared nine % | Reverse % | Conflicts kept | After veto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 344k temporal | 73.67 | 91.67 | 605 | 0 | 75.56 | 100.00 | 0 | 0 |
| Compact memory | 70.40 | 91.67 | 0 | 0 | 70.73 | 91.67 | 0 | 0 |
| 344k head | 73.67 | 91.67 | 606 | 0 | 75.56 | 100.00 | 0 | 0 |
| 344k joint | 74.18 | 91.67 | 596 | 0 | 76.06 | 100.00 | 0 | 0 |
| 344k specialist | 74.12 | 91.67 | 596 | 0 | 76.03 | 100.00 | 0 | 0 |
| Compact head | 70.29 | 91.67 | 0 | 0 | 70.73 | 91.67 | 0 | 0 |
| Compact joint | 71.30 | 91.67 | 0 | 0 | 71.77 | 91.67 | 0 | 0 |
| Compact specialist | 71.29 | 91.67 | 0 | 0 | 71.80 | 91.67 | 0 | 0 |

The joint 344k gains 0.51 points in native planning. Its native
resolver still lets 596 conflicts through before the host check.
The compact joint model gains 0.90 points and retains zero conflicts.
No reversed case survives the host safeguard.

### Transfer to four processes

Freeze each encoder and trajectory module. Fit a new 320-step readout
per process to predict the next pair within 48 hours, including empty
slots. Repeat the same chronological test cohorts of 1,403 loans,
1,215 international trips, 2,422 domestic trips and 1,692 payments.
Use the earlier independent risk cohorts with correction across
four processes.

| Model | Loans % | Trips % | Domestic % | Payments % | Loan coverage % | Errors / selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 72.32 | 50.78 | 56.73 | 56.19 | 49.94 | 9 / 2,102 |
| One-hot | 75.62 | 53.53 | 57.29 | 56.13 | 53.79 | 3 / 2,264 |
| E5 | 74.89 | 52.15 | 54.86 | 56.23 | 52.58 | 1 / 2,213 |
| 344k greedy | 75.41 | 52.84 | 55.42 | 55.93 | 53.60 | 0 / 2,256 |
| 344k temporal | 75.17 | 52.78 | 57.31 | 56.09 | 53.53 | 0 / 2,253 |
| Compact memory | 75.36 | 53.14 | 57.35 | 55.95 | 53.74 | 0 / 2,262 |
| 344k head | 75.17 | 52.78 | 57.31 | 56.09 | 53.53 | 0 / 2,253 |
| 344k joint | 75.34 | 52.70 | 55.16 | 55.87 | 53.12 | 0 / 2,236 |
| 344k specialist | 75.24 | 52.76 | 55.15 | 55.95 | 53.29 | 0 / 2,243 |
| Compact head | 75.36 | 53.14 | 57.35 | 55.95 | 53.74 | 0 / 2,262 |
| Compact joint | 75.50 | 53.14 | 55.33 | 55.89 | 53.74 | 0 / 2,262 |
| Compact specialist | 75.46 | 52.95 | 55.16 | 55.93 | 53.69 | 0 / 2,260 |

Only the loan cohort has certified coverage. The compact joint readout
makes zero observed errors on 2,262 repeated accepted cases, including
345 empty pairs. Its domestic transfer falls by 2.02 points against its
parent. These process certificates apply only to their own readouts.

## Next experiments

1. Align the compact predictor with the large encoder before joint tuning.
   Measure both free trajectories and typed decisions against greedy 344k.
2. Train on additional labeled support and invoice histories with unseen
   templates. Separate the adapter ablation from the field loss.
3. Filter before both encoders and benchmark raw input preparation.
   Obtain conflict adjudications to learn source authority separately from role.
4. Collect an independent, larger risk cohort and evaluate coverage at fixed
   error bounds. Report calibration relative to prevalence alongside the
   existing absolute gate. Preserve the host veto.

## Reproduction

Prepare [the previous checkpoints, caches and frozen source policies](flow-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2. Run one
CUDA job at a time. The source script streams the pinned public sample.
Keep all checkpoints, policies, raw datasets and run output outside Git.

```sh
mkdir -p runs/coadapt
python scripts/coadapt_source.py
python scripts/coadapt_events.py
python scripts/coadapt_fit.py data/typed_decisions
python scripts/coadapt_official.py data/typed_decisions > runs/coadapt/official.txt
python scripts/coadapt_official.py data/typed_decisions --replay > runs/coadapt/replay.txt
python scripts/coadapt_official.py data/typed_decisions --replay > runs/coadapt/repeat.txt
python scripts/coadapt_official.py --report
python scripts/coadapt_stress.py data/typed_decisions
python scripts/coadapt_prepare.py data/typed_decisions
python scripts/coadapt_transfer.py data/typed_decisions
python scripts/coadapt_transfer.py --native
python scripts/coadapt_transfer.py --memory
pytest -q tests/test_coadapt.py tests/test_flow.py tests/test_jointcast.py
```
