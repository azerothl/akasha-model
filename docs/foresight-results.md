# Recurrent next contexts, explicit memory and joint abstention

Keep V0 as the default. The new 344k and compact variants improve exact
accuracy relative to V0, but neither establishes a gain over its native
starting point. Neither qualifies at the 5% error limit. V0 also fails
that risk test. It remains the existing default, without a certificate
for autonomous five-field decisions.

## Official CUDA comparison

Start with the [344k and compact checkpoints](scaleup-results.md).
Use the same RTX 4080 SUPER and seeds 17, 29 and 41. Keep the official
1,000 training, 100 validation, 100 independent risk and 400 test cases.
Exact requires all five correct fields before abstention. Average metrics
over seeds, which repeat the same dossiers. All rows use the same common
prepacked inputs. Graph p95 includes copies, execution, marginals and CPU
readback. Live replay adds semantic encoding, routing where applicable,
calibration and abstention. Application I/O remains outside the timer.

| Model | Exact % | Field % | Graph p95 ms | Live median ms | Live p95 ms | Calibrated Brier | Metadata % | Stress % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.801 | 0.520 | 0.855 | 0.0390 | — | — |
| Conditional E5 | **19.67** | **64.72** | 1.321 | 3.666 | 4.322 | 0.1527 | 19.25 | 19.10 |
| E5 with memory | 19.25 | 64.62 | 1.421 | 3.692 | 4.414 | 0.1524 | 18.83 | 9.72 |
| Adaptive E5 | 19.33 | 64.37 | 1.382 | 3.734 | 4.396 | 0.1530 | 19.67 | 19.10 |
| 344k or E5 | 18.83 | 63.80 | 1.499 | 1.157 | 3.927 | 0.1541 | 18.83 | 14.24 |
| Native 344k | 18.50 | 62.50 | 1.421 | 1.015 | 1.469 | 0.1458 | 18.25 | 9.72 |
| 344k control | 18.42 | 62.03 | 1.501 | 0.994 | 1.397 | 0.1464 | 18.92 | 11.11 |
| 344k single | 18.00 | 62.00 | 1.478 | 1.006 | 1.458 | 0.1464 | 18.17 | 10.42 |
| 344k recurrent | 18.33 | 62.45 | 1.539 | 1.046 | 1.470 | 0.1477 | 18.33 | 11.11 |
| + explicit states | 17.92 | 62.07 | 1.588 | 1.049 | 1.496 | 0.1446 | 17.58 | 9.03 |
| + preservation | 18.42 | 62.25 | 1.535 | 1.048 | 1.479 | 0.1476 | 17.83 | 10.76 |
| + joint abstention (full 344k) | 18.25 | 62.55 | 1.610 | 1.077 | 1.511 | 0.1434 | 17.83 | 11.11 |
| Native compact | 17.83 | 62.57 | 1.358 | 0.928 | 1.343 | 0.1379 | 17.50 | 12.85 |
| Compact single | 17.50 | 62.43 | 1.421 | 0.965 | 1.461 | 0.1382 | 17.00 | 13.89 |
| Full compact | 17.67 | 62.48 | 1.546 | 1.038 | 1.480 | 0.1368 | 17.33 | 11.81 |

The previous compact forecast was used in process transfer. Compact
single also exposes it to a new official decision head. E5 routing uses
219 of 1,200 requests. All new native heads run without E5 at inference.
Metadata adds archive fields and stress covers 96 variations of 12
authored scenarios. Rotate execution after 32 warmups, single requests
only. Eager and graph scores match within tolerance. Cached and live
routing and decisions agree. Single and batch calibration agree.
A second live replay with the same policies reproduced the stress
scores and abstentions. Its mean p95 was 0.784 ms for V0, 1.410 ms
for native 344k, 1.348 ms for native compact, 1.530 ms for full 344k,
1.494 ms for full compact, and 3.851 ms for 344k or E5. The table
uses the first replay. Timings on a shared desktop GPU vary.

Average paired differences per dossier before bootstrapping 10,000
times within workflows. The exploratory 95% intervals in percentage
points include zero for recurrent versus single (+0.33, −0.42 to +1.08),
full 344k versus native 344k (−0.25, −1.25 to +0.83), and full compact
versus native compact (−0.17, −1.17 to +0.83). Full 344k versus V0
gains 14.00 points (+10.83 to +17.25). Reuse of these cases over many
rounds and multiple comparisons limit interpretation.

## What the networks learn

1. **Future contexts.** Freeze each native encoder and its existing
   one-step head. Initialize a 96-dimensional recurrent state from the
   three observed pairs. A shared GRU cell consumes the predicted
   384-dimensional context twice, without seeing the true future. Fit
   against centered E5 pair embeddings at temperature 0.08. Each origin
   and seed receives one shuffled pass with 673 batches of up to 512.
   The 343,940 first pairs match the previous windows exactly. Of these,
   166,154 have a second pair and 61,323 a third. Mask incomplete pairs
   and respect timestamp ties and training cutoffs. The recurrent feature
   is the normalized weighted sum with weights 1, 0.5 and 0.25.
2. **Temporal memory.** Train a relation head sharing the decision
   projection on 64 short examples per update. The resolver allocates
   probability to confirmed, missing, revoked or contradictory information.
   Missing input is observed directly. Withdrawals remove status mass
   instead of asserting an opposite. A changed clause bypasses stale
   exact recall. The resolver runs explicitly in the clause probes.
   The official task receives the shared representation learned from
   these probes' training vocabulary. Its three segments are not treated
   as explicit temporal relations.
3. **Preservation.** Distill the conditional E5 posterior when the teacher
   corrects a wrong native decision on training data. Otherwise retain
   the native posterior. Penalize losing a previously correct logit margin,
   capped at 0.5. On test, adding preservation reduces lost native 344k
   successes from 40 to 19 across repeats, but new successes also fall
   from 33 to 18. Of 77 possible E5 corrections, recovery falls from 9
   to 2. Adding joint abstention yields 19 losses and 16 gains.
4. **Abstention.** Train a success logit on the shared hidden state,
   maximum probability, margin and negative entropy. Use binary
   cross-entropy plus expected cost, with unit cost for an error and
   0.05 for refusing. The learned score also enters the existing
   hierarchical calibrator alongside tuple mass and field probabilities.

Train the eight decision variants for 320 updates of 48 dossiers per
seed with identical draws. Use the same residual head with a zero future
for control and one forecast for single. The forecast and native models
are frozen during these updates. The full variants combine all four
changes. Equal updates do not imply equal FLOPs.

## Risk and failure analysis

At a diagnostic raw success cutoff of 0.95, full 344k makes 1 error
out of 1,150 training accepts and 356 out of 403 test accepts. Full
compact goes from 0/795 to 266/295. These are counts over three repeats.
On test the raw heads predict mean success of 69.05% and 59.83% with
actual exact rates of 18.25% and 17.67%. Validation calibration lowers
the estimates to 20.98% and 21.41%. The raw success heads have Brier
scores of 0.4950 and 0.4263 respectively. Among the top 10% by
calibrated confidence only 52/120 and 55/120 decisions are correct.
The severe train-to-test shift makes raw acceptance unsuitable.

Follow the [fixed grid and one-sided binomial correction](stream-results.md#routing-and-abstention).
No seed qualifies for a model, field or learned score. Even the lowest
calibrated upper risk bounds are 77.18% for full 344k and 79.30% for
full compact. Certified coverage is zero. Error conditional on certified
acceptance is undefined. The calibrated Brier limit is V0 plus 0.01,
or 0.0490, and all candidates exceed it. Brier depends in part on the
underlying success frequency. The 100 risk dossiers remain insufficient
for a per-field certificate even with perfect accuracy.

The controlled memory probe uses three languages and held-out connectors.
Full 344k identifies all 54 missing and 54 withdrawn states across
repeats, but only 34/54 contradictions. Full compact identifies 32/54
contradictions. In the larger simulated plan suite, pre-host withdrawal
accepts drop from 192/768 and 228/768 to zero. Conflict accepts remain
606/4,992 and 507/4,992, concentrated on “concurrently” and “en parallèle”.
The host rule requiring resolution of parsed changes still blocks them
all. Optimal decisions across the nine plan views fall from 74.75% to
73.69% and from 72.67% to 72.17% respectively. The host retains veto
authority.

## Direct multi-horizon evaluation

Take one prefix at the sixth completed event of the February loan
cohort, including ties. Score only pairs observed before March 1.
The initial 48-hour eligibility rule selects the same cohort as the
transfer task. This diagnostic uses the remainder of February for its
multi-step targets and excludes incomplete pairs. There are 1,195,
1,078 and 917 observations at horizons one through three. The last
column requires all six activities correct among the 917 complete cases.
All labels were represented in the training vocabulary.

| Encoder and method | Pair 1 % | Pair 2 % | Pair 3 % | Entire sequence % |
| --- | ---: | ---: | ---: | ---: |
| 344k repeat first prediction | 75.06 | 14.69 | 11.05 | 10.61 |
| 344k greedy feedback | 75.06 | 62.55 | 34.53 | 29.37 |
| 344k recurrent | 75.06 | 59.43 | 32.39 | 23.74 |
| Compact repeat first prediction | 74.98 | 14.84 | 11.23 | 10.80 |
| Compact greedy feedback | 74.98 | 62.74 | 34.68 | 29.23 |
| Compact recurrent | 74.98 | 55.94 | 29.70 | 20.68 |

The additional greedy control decodes the top predicted pair, encodes
its text, slides the window by one pair and reapplies the frozen
predictor. It outperforms the learned recurrence on both later horizons.
Both methods operate without true future inputs.

## External transfer and abstention

Reuse the [three chronological process cohorts](scaleup-results.md#transfer-and-per-process-abstention).
Add [BPI 2020 Request for Payment](https://doi.org/10.4121/uuid:895b26fb-6f25-46eb-9e48-0dca26fcd030),
excluded from all representation training. Apply the domestic cohort
protocol at the third completed event. Train a new head on 3,294 payment
cases, fit confidence on 905, select a cutoff on 767, and evaluate on
1,692 later cases. Five test targets outside the 23 training pairs
count as errors. Empty pairs account for 752 payment test cases. The
training frequency control conditioned on last activity gets 55.85%.

Train one supervised classification head per process for 320 updates
of 96 examples on frozen features. Here "single" adds the original
forecast, "roll" substitutes an equal-width recurrent feature and
"cost" adds a learned success output and joint refusal cost to roll.
This is supervised transfer with separately fitted process heads.
Fit shared and process-specific logistic confidence effects on 4,648
cases and select thresholds separately on 3,907 later cases. Correct
the one-sided bound over four processes and four cutoffs per predictor.
The added cohort changes calibration relative to the previous run.

| Encoder | Loans % | International % | Domestic % | Payments % | Loans coverage % | Loans errors / accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 72.32 | 50.78 | 56.73 | 56.19 | 49.94 | 9 / 2,102 |
| One-hot | 75.62 | 53.53 | 57.29 | 56.13 | 53.79 | 3 / 2,264 |
| E5 | 74.89 | 52.15 | 54.86 | 56.23 | 52.58 | 1 / 2,213 |
| 344k | 75.22 | 52.65 | 55.11 | 56.07 | 53.31 | 1 / 2,244 |
| 344k single | 75.36 | 52.65 | 57.40 | 55.97 | 53.74 | 0 / 2,262 |
| 344k roll | 75.36 | 52.67 | 55.49 | 55.95 | 53.50 | 0 / 2,252 |
| 344k cost | 75.17 | 53.17 | 57.27 | 56.09 | 53.86 | 5 / 2,267 |
| Compact | 75.29 | 52.92 | 54.87 | 55.89 | 53.58 | 0 / 2,255 |
| Compact single | 75.53 | 52.98 | 55.11 | 55.93 | 53.53 | 0 / 2,253 |
| Compact roll | 75.46 | 52.76 | 54.84 | 56.03 | 53.17 | 4 / 2,238 |
| Compact cost | 75.43 | 53.00 | 54.84 | 55.99 | 53.86 | 5 / 2,267 |

Only loans qualify. The compact single predictor accepts 747 to 753
of 1,403 loans per seed. Its largest nominal one-sided 95% upper
test bound is 0.40%. Across the repeated predictions, 340 accepts
forecast two empty slots. The three seeds share the same test dossiers.
The other processes have zero certified coverage. No process results
enter the official promotion test.

## Reproduction

Prepare the [previous data, caches and weights](scaleup-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2. Store
the original compressed RequestForPayment.xes.gz from the linked record
as `runs/foresight/payments.xes.gz`. The loader checks its SHA-256.
Keep downloads, fitted models, policies and logs outside Git.
Run sequentially on CUDA.

```sh
python scripts/foresight_data.py
python scripts/foresight_roll.py
python scripts/foresight_fit.py data/typed_decisions
python scripts/foresight_official.py data/typed_decisions
python scripts/foresight_official.py data/typed_decisions --replay
python scripts/foresight_transfer.py
python scripts/foresight_audit.py data/typed_decisions
python scripts/foresight_roll.py --audit
python scripts/foresight_official.py data/typed_decisions --replay
```

The audit commands use frozen weights. The first replay supplies the
table and the second checks timing variability. Raw success diagnostics
never override the independently selected thresholds.
