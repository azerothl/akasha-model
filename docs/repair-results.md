# Selective NCM transfer, held-out calibration and one-pass residuals

**Keep V0 as the default.** The corrected 344k still leads native
models with 232 exact predictions out of 1,200. Continuing the
probabilistic compact reaches 209 at about V0 latency. Filtering
teacher fields gives 208 or 206. None of the candidates clears
the joint Brier limit or the 5% risk check. V0 itself has no
certificate for autonomous decisions. Preserve the host veto.

## Paired official evaluation

Start from the [corrected 344k and probabilistic compact](relay-results.md).
Use the same frozen V0 checkpoints and the standard five-question
workflow decoder. Preserve 1,000 training dossiers, 100 validation,
100 independent risk and 400 test cases. The three seeds 17, 29
and 41 repeat the same test dossiers. Count all five answers correct
for exact accuracy and score individual fields separately, before
any abstention. Average the per-seed percentages and percentiles.

| Model | Exact % | Field % | Joint Brier | Graph p95 ms | Live p50 ms | Live p95 ms | Repeat p95 ms | Metadata % | Stress % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.0390 | 0.878 | 0.545 | 0.753 | 0.803 | 4.33 | 0.00 |
| Conditional E5 | 19.67 | 64.72 | 0.1527 | 1.610 | 3.636 | 4.153 | 4.286 | 19.25 | 19.10 |
| 344k correction | 19.33 | 62.75 | 0.1515 | 2.098 | 1.209 | 1.582 | 1.529 | 18.50 | 11.46 |
| Soft | 16.42 | 60.87 | 0.1262 | 0.561 | 0.495 | 0.762 | 0.763 | 16.75 | 2.43 |
| Continued | 17.42 | 61.00 | 0.1330 | 0.535 | 0.482 | 0.725 | 0.766 | 17.08 | 3.82 |
| Selective | 17.33 | 60.62 | 0.1314 | 0.543 | 0.481 | 0.732 | 0.737 | 17.33 | 3.82 |
| Verified | 17.17 | 61.32 | 0.1354 | 0.535 | 0.480 | 0.739 | 0.791 | 17.00 | 3.47 |
| Soft + hidden residual | 15.50 | 60.10 | 0.1172 | 0.556 | 0.491 | 0.748 | 0.777 | 15.83 | 2.43 |
| Soft + posterior residual | 15.50 | 55.65 | 0.1166 | 0.564 | 0.488 | 0.771 | 0.762 | 15.67 | 4.51 |
| Selective + posterior residual | 15.83 | 55.92 | 0.1188 | 0.553 | 0.489 | 0.778 | 0.773 | 16.00 | 7.99 |
| Verified + posterior residual | 14.58 | 54.77 | 0.1095 | 0.584 | 0.486 | 0.755 | 0.767 | 14.42 | 7.99 |
| Soft + projection | 16.25 | 60.75 | 0.1334 | 0.590 | 0.485 | 0.745 | 0.774 | 16.33 | 2.78 |
| Continued + projection | 17.33 | 60.78 | 0.1323 | 0.574 | 0.490 | 0.765 | 0.811 | 17.33 | 1.74 |
| Native proxy | 13.92 | 58.63 | 0.1094 | 0.541 | 0.475 | 0.761 | 0.768 | 14.08 | 3.82 |
| Soft to 344k | 17.17 | 60.85 | 0.1412 | 2.362 | 0.624 | 1.671 | 1.740 | 16.75 | 1.39 |

Measure one request at a time on an RTX 4080 SUPER with rotating
order and 32 warmups. Graph time includes copies, joint decoding,
CPU readback and dispatch on prepacked inputs. The qualification
loop interleaves eager checks outside the timer. Live replay uses
frozen policies, prepared base question tensors and on-demand text
features, joint and field calibration, masking and routing. E5 runs
online only for its reference. Application I/O and the separate
temporal probes are outside the timer. GPU load differs between loops.

Check graph outputs against eager inference and both branches of
the conditional path against standalone execution. Verify cached
versus live decisions, probabilities, confidence, masks and routes.
Both replays agree on stress scores, metadata counts, routing and
abstentions. Twice the V0 live p95 is 1.505 and 1.607 ms in the two
runs. The corrected 344k misses the first budget and meets the second.
The compact continuations meet both. The two-pass reference calls
the corrected teacher on 450 of 1,200 requests and misses both.

Metadata adds archive fields. Stress uses 96 variations of 12 authored
scenarios per seed. Continued and Selective each get 11 of 288 stress
predictions right, compared with seven for Soft, 33 for the corrected
344k and 55 for E5. The strongest residuals on stress get 23 but
lose accuracy on the main test. These small tests are exploratory.

## 1. Select the teacher signal per field

**Soft** is the previous probabilistically distilled standalone
compact. Start three continuations at its exact weights. Use identical
seeds, 673 updates, 48 typed training dossiers per step and one more
pass over 343,940 observed windows of loans, fines and incidents.
Predict the continuous representation of the next activity pair against
the process bank at temperature 0.08 and weight 0.25. Keep the same
compact architecture and hard-label objective for all arms.

* **Continued** repeats the full softened distribution of the frozen
  differential 344k teacher over valid tuples.
* **Selective** uses the compact distribution as the anchor. For a
  field where the teacher's best tuple is correct, add the difference
  of teacher and anchor log marginals at temperature 2 to the
  corresponding field terms. Multiply the correction by 2 to return
  to logit units. Preserve the anchor's interaction terms. Correlations
  can still change a neighboring field's marginal.
* **Verified** also requires agreement with an independently trained
  native 344k that excluded the training dossier in question. The
  historical teacher remains the source of the softened targets.

The teacher is correct on 13,865 of 15,000 repeated training fields.
The second filter retains 8,423. The historical teacher has seen
the training labels. Neither rule consumes risk or test labels.

Pair by test dossier, average across seeds and resample within
workflows 10,000 times. Continued gains 13.17 points against V0
(95% interval +10.00 to +16.42) and 1.00 against Soft (−0.33 to
+2.33). Selective versus Continued is −0.08 (−0.83 to +0.67).
Verified versus Continued is −0.25 (−1.25 to +0.75). No additional
benefit of filtering is established. The corrected 344k gains 15.08
points over V0 (+11.83 to +18.42). We reused these cases across
many experiments. Projections and adapted calibration were added
after the first comparison. These intervals are descriptive.

## 2. Learn field risk outside the training fold

Reconstruct both native networks and the native teacher's soft
distillation in five folds per seed. Keep duplicate contexts together.
Each fold builds the priors and all three fits on 800 training dossiers.
Predict the other 200 once. Check coverage, task order, fold assignment
and finite outputs. The historical corrected teacher and Soft weights
cannot serve as held-out predictors because both saw all training
labels. The 45 fold fits therefore produce **proxy** risk data.

| Model trained within each fold | Seed 17 exact / 1,000 | Seed 29 | Seed 41 |
| --- | ---: | ---: | ---: |
| Native 344k | 177 | 170 | 168 |
| Native distilled compact | 172 | 186 | 177 |

Fit a hierarchical joint score and the field-specific logistic
[partial answer policy](relay-results.md#2-partial-answers-and-error-estimates)
on those 1,000 predictions. Compare with fitting on the 100 validation
dossiers alone. For transfer, interpolate the two sets of coefficients
using weights 0, 0.25, 0.5, 0.75 and 1 for the held-out model. Choose
weights separately for joint and partial Brier by five-fold validation
on whole dossiers. Refit on validation and freeze before applying the
independent risk grid. The final rows use this adaptation for native
arms except the matching proxy, which uses held-out calibration alone.
V0, E5 and the two-pass reference keep their validation-only calibration.

The last four columns illustrate a **diagnostic** field threshold of
0.95 across 6,000 repeated fields. A dossier counts once if any
field is returned, and fails if any returned field is wrong.

| Model | Joint validation | Joint held-out | Joint final | Field validation | Field final | Returned | Wrong | Dossiers | Bad dossiers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0.0390 | n/a | 0.0390 | 0.2294 | 0.2294 | 0 | 0 | 0 | 0 |
| Conditional E5 | 0.1527 | n/a | 0.1527 | 0.2083 | 0.2083 | 320 | 26 | 267 | 23 |
| 344k correction | 0.1526 | 0.1567 | 0.1515 | 0.2152 | 0.2137 | 219 | 20 | 176 | 18 |
| Soft | 0.1281 | 0.1305 | 0.1262 | 0.2233 | 0.2210 | 72 | 5 | 59 | 4 |
| Continued | 0.1360 | 0.1387 | 0.1330 | 0.2237 | 0.2192 | 35 | 3 | 32 | 3 |
| Selective | 0.1332 | 0.1377 | 0.1314 | 0.2233 | 0.2186 | 35 | 3 | 33 | 3 |
| Verified | 0.1393 | 0.1375 | 0.1354 | 0.2265 | 0.2238 | 47 | 4 | 41 | 3 |
| Soft + hidden residual | 0.1222 | 0.1214 | 0.1172 | 0.2235 | 0.2199 | 21 | 0 | 21 | 0 |
| Soft + posterior residual | 0.1178 | 0.1267 | 0.1166 | 0.2273 | 0.2232 | 78 | 1 | 58 | 1 |
| Selective + posterior residual | 0.1191 | 0.1283 | 0.1188 | 0.2231 | 0.2201 | 32 | 0 | 30 | 0 |
| Verified + posterior residual | 0.1129 | 0.1184 | 0.1095 | 0.2219 | 0.2184 | 60 | 4 | 44 | 4 |
| Soft + projection | 0.1359 | 0.1296 | 0.1334 | 0.2286 | 0.2271 | 81 | 9 | 67 | 6 |
| Continued + projection | 0.1354 | 0.1377 | 0.1323 | 0.2245 | 0.2214 | 57 | 6 | 46 | 6 |
| Native proxy | 0.1207 | 0.1094 | 0.1094 | 0.2301 | 0.2229 | 64 | 4 | 62 | 4 |
| Soft to 344k | 0.1412 | n/a | 0.1412 | 0.2255 | 0.2255 | 106 | 12 | 84 | 11 |

Direct transfer worsens joint Brier on the two starting models.
Adapting the coefficients brings the corrected 344k from 0.1526
to 0.1515 and Soft from 0.1281 to 0.1262. The promotion limit remains
V0 plus 0.01, or 0.0490. Absolute Brier also depends on the underlying
success rate, which is very low for V0.

Keep the [one-sided exact risk procedure](stream-results.md#routing-and-abstention).
Correct across four thresholds for each frozen policy, and additionally
across five fields for individual field certification. Also audit a
policy returning at most the highest-confidence field. The best
joint upper bound is 62.87% with one error in seven cases. The best
partial upper bound is 16.08% with zero errors in 25 cases. No raw,
calibrated, per-field, partial or single-field threshold qualifies.
Certified coverage is zero and error on certified cases is undefined.

**Additional 200-case audit.** Refit the exact native proxy recipe
using the full native training checkpoints and their training-only
priors. Its risk model uses only out-of-fold predictions from the
1,000 training dossiers. This allows a separate diagnostic pooling
the 100 validation and 100 risk dossiers without fitting any coefficients
on them. Keep the original 100-case result as the official check.
The best partial upper bound on the 200 cases is 16.36% with five
errors in 74 accepts. This reuses existing data and gives no extra
independent examples for the historical teacher. Never pool seeds as
independent observations.

## 3. Retain the current observation in temporal memory

A multilingual classifier estimates ordered change, simultaneous
states, withdrawal or uncertainty. For ordered changes a separate
probability chooses the newer side. Encode the operator alone and in
English, French and Spanish pending/approved frames in both orders.
Center each view on training phrases only. Train for 160 updates
with a consistency loss between swapped frames. At inference average
the seven predictions and reject an uncertain class or a gap below
0.15. Compare against requiring six votes and additionally requiring
agreement with ridge on the isolated expression. The shared memory
retains the first state for retrospective clauses and the last for
updates. It marks conflicts, withdrawals and unknown changes separately.

Use the controlled grammar and frozen multilingual E5 in this
separate test. The first glossary contains 115 operators and 12
uncertain phrases. After inspecting errors on the initial 83 probes,
add 24 examples including translations of known failures. Keep all
test strings out of training. Reserve 24 further expressions for
the follow-up. Some probes share linguistic roots with training.

Counts are correct / wrong / abstained over three seeds, with
249 repeated initial predictions and 72 reserve predictions.
The ambiguity column counts accepted uncertain or compound expressions
out of 45. Plan counts below are **before** the independent host veto,
on the 344k encoder.

| Glossary and method | Initial 83 | Reserve 24 | Ambiguities accepted | Conflicts accepted / 4,992 | Retrospective accepts / 768 | Retrospective errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 115 Ridge | 219 / 15 / 15 | 66 / 3 / 3 | 0 | 128 | 128 | 0 |
| 115 Nearest | 171 / 6 / 72 | 54 / 0 / 18 | 0 | 0 | 0 | 0 |
| 115 Local support | 161 / 3 / 85 | 48 / 0 / 24 | 0 | 0 | 0 | 0 |
| 115 Direction | 211 / 22 / 16 | 66 / 6 / 0 | 6 | 128 | 128 | 0 |
| 115 Six votes | 201 / 8 / 40 | 66 / 6 / 0 | 6 | 128 | 128 | 0 |
| 115 Six votes and ridge | 198 / 8 / 43 | 66 / 3 / 3 | 0 | 128 | 128 | 0 |
| 139 Ridge | 225 / 9 / 15 | 66 / 3 / 3 | 0 | 0 | 128 | 0 |
| 139 Nearest | 174 / 6 / 69 | 54 / 0 / 18 | 0 | 0 | 0 | 0 |
| 139 Local support | 149 / 0 / 100 | 42 / 0 / 30 | 0 | 0 | 0 | 0 |
| 139 Direction | 218 / 9 / 22 | 66 / 6 / 0 | 6 | 0 | 128 | 0 |
| 139 Six votes | 197 / 5 / 47 | 66 / 3 / 3 | 6 | 0 | 128 | 0 |
| 139 Six votes and ridge | 194 / 3 / 52 | 66 / 3 / 3 | 0 | 0 | 128 | 0 |

The old glossary leaves 128 conflicts accepted even with six votes
and ridge agreement. With the larger glossary the same method reaches
zero in 4,992 and keeps 128 correct retrospective decisions. All 128
come from seed 17. Ridge alone also removes those conflicts with the
new examples. The gain cannot be attributed to the neural classifier
alone. On the 24 reserve expressions the combined method gets 22
correct, abstains on one and treats “c'était alors” as a forward
update on all three seeds. Rejecting explicit compounds is a parser
rule. Transfer to unconstrained text remains unproven.

The host still rejects unresolved multi-event clauses, including
the retrospective accepts. On the nine planning views the combined
resolver gives 75.56% optimal plans with the 344k encoder, 54.84%
with Soft and 54.91% with Verified. Neither compact accepts any of
the retrospective probes. These tests run separately from the official
typed decisions. Their E5 features and costs are outside the live
five-field timings.

## 4. Correct a compact decision in a single pass

The compact computes its three segment embeddings, predicted next
context, hidden decision state and tuple scores once. A zero-initialized
32-unit residual head reads the 25 field probabilities, optionally
with the hidden vector. It estimates error separately for each field
and scales a bounded correction before joint decoding. Train for
320 updates with 48 cases, hard labels, KL regularization and an
error loss. The hidden variant uses the frozen Soft model. The
posterior-only variant uses out-of-fold compact scores and transfers
the learned mapping to Soft, Selective and Verified.

Both residuals on Soft reach 15.50%. The posterior version transfers
poorly to Verified, losing 2.58 points (−4.58 to −0.67). In a follow-up,
fit a ridge projection directly from the three segment vectors, future
and normalized hidden state to trusted teacher log-marginal corrections.
Clip the changes to one logit at inference. Continued with projection
scores 17.33% against 17.42% without it (−1.17 to +1.00 for the
difference). The one-pass designs save time relative to conditional
execution, with no established accuracy gain over their compact base.

## Forecasting future contexts

Feed predicted activity pairs back into the sliding window on the
[February loan diagnostic](relay-results.md#future-context-and-process-transfer).
Score the three horizons on 1,195, 1,078 and 917 cases per seed.
Complete success requires six correct events on all 917 eligible
cases. The residuals and differential correction operate only on
typed decisions. The greedy 344k row uses its original forecaster.

| Model | Pair 1 % | Pair 2 % | Pair 3 % | All six events % |
| --- | ---: | ---: | ---: | ---: |
| 344k greedy | 75.06 | 62.55 | 34.53 | 29.37 |
| Soft | 76.12 | 62.74 | 34.68 | 28.90 |
| Continued | 76.18 | 62.74 | 34.68 | 28.90 |
| Selective | 76.23 | 62.77 | 34.71 | 28.93 |
| Verified | 76.12 | 62.74 | 34.68 | 28.90 |
| Native proxy | 75.96 | 62.71 | 34.68 | 29.15 |

On four chronological cohorts, freeze the encoder and predictor,
train a fresh readout per process for 320 steps and predict the
activity pair within 48 hours including empty slots. Keep 1,403
loans, 1,215 international and 2,422 domestic trips and 1,692 payments.
Use the same preceding risk cohorts and four-process correction as
in the [previous transfer test](branch-results.md#transfer-across-processes).

| Features | Loans % | International % | Domestic % | Payments % | Loans coverage % | Loan errors / accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 72.32 | 50.78 | 56.73 | 56.19 | 49.94 | 9 / 2,102 |
| One-hot | 75.62 | 53.53 | 57.29 | 56.13 | 53.79 | 3 / 2,264 |
| E5 | 74.89 | 52.15 | 54.86 | 56.23 | 52.58 | 1 / 2,213 |
| 344k greedy | 75.41 | 52.84 | 55.42 | 55.93 | 53.60 | 0 / 2,256 |
| Soft | 75.46 | 52.89 | 57.25 | 55.85 | 53.41 | 0 / 2,248 |
| Continued | 75.43 | 53.33 | 57.25 | 55.91 | 53.86 | 0 / 2,267 |
| Selective | 75.46 | 53.31 | 57.28 | 55.97 | 53.88 | 0 / 2,268 |
| Verified | 75.46 | 52.87 | 57.43 | 55.85 | 53.96 | 0 / 2,271 |
| Native proxy | 75.55 | 53.22 | 54.91 | 56.01 | 53.98 | 0 / 2,272 |

Only the loan forecasts qualify. Verified records zero errors on
2,271 repeated accepts including 345 empty pairs. These repeats
cover the same 1,403 test cases. This result cannot qualify a
default for the five-field task. The first-pair and complete-trajectory
differences among the three continuations are small.

## Reproduction

Prepare the [previous checkpoints and caches](relay-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2.
Use the ignored runs/repair directory or set AKASHA_REPAIR_DIR to a
local scratch directory for the new artifacts. Run sequentially on
CUDA. Keep generated data, policies, weights and logs outside Git.

```sh
python scripts/repair_folds.py data/typed_decisions
python scripts/repair_fit.py data/typed_decisions
python scripts/repair_official.py data/typed_decisions
python scripts/repair_official.py data/typed_decisions --replay
python scripts/repair_official.py data/typed_decisions --replay
python scripts/repair_memory.py
python scripts/repair_memory.py --extended
python scripts/repair_transfer.py data/typed_decisions
pytest -q tests/test_repair.py tests/test_relay.py
```
