# Three future contexts, temporal transfer and rare errors

**Keep V0 as the default.** The corrected 344k remains the most
accurate native model. The best new compact on clean dossiers is
Temporal with 207 exact decisions over 1,200 evaluations, compared
with 209 for the existing Continued checkpoint, 232 for the corrected
344k, 236 for conditional E5 and 51 for V0. Combined is more stable
under distracting evidence. All compact models meet both live latency
limits. None qualifies for autonomous decisions. Keep the host veto.

## Paired official evaluation

Start from the [corrected 344k and continued probabilistic compact](repair-results.md).
Retain 1,000 training dossiers, 100 validation dossiers, 100 independent
risk dossiers and 400 test dossiers. Seeds 17, 29 and 41 repeat the
same cases. Count a decision as exact when all five fields agree with
the labels. Score predictions before abstention. Use the existing
valid-tuple decoder and the same frozen V0 checkpoints.

| Model | Exact % | Field % | Joint Brier | Graph p95 ms | Live p50 ms | Live p95 ms | Repeat p95 ms | Metadata % | Authored stress % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.0390 | 0.710 | 0.484 | 0.700 | 0.754 | 4.33 | 0.00 |
| Conditional E5 | 19.67 | 64.72 | 0.1527 | 1.275 | 3.607 | 4.106 | 4.203 | 19.25 | 19.10 |
| 344k correction | 19.33 | 62.75 | 0.1515 | 1.729 | 1.145 | 1.510 | 1.588 | 18.50 | 11.46 |
| Continued | 17.42 | 61.00 | 0.1330 | 0.499 | 0.433 | 0.728 | 0.793 | 17.08 | 3.82 |
| Matched continuation | 17.08 | 60.73 | 0.1307 | 0.503 | 0.408 | 0.726 | 0.760 | 17.00 | 0.35 |
| Three horizons | 17.17 | 60.92 | 0.1318 | 0.527 | 0.423 | 0.722 | 0.737 | 17.00 | 1.39 |
| Temporal | 17.25 | 60.95 | 0.1329 | 0.532 | 0.421 | 0.725 | 0.754 | 17.33 | 3.12 |
| Augmented | 17.00 | 60.00 | 0.1290 | 0.541 | 0.418 | 0.744 | 0.762 | 17.00 | 5.21 |
| Combined | 17.00 | 60.15 | 0.1292 | 0.517 | 0.413 | 0.692 | 0.784 | 17.00 | 5.56 |

Time one request at a time on the RTX 4080 SUPER, with rotating
model order and 32 warmups. Average per-seed percentiles. Graph
timing includes transfers, joint decoding and CPU readback from
prepacked inputs. The qualification loop checks eager parity outside
the timer. Live replay includes online trigram or E5 extraction,
calibration, masking and dispatch. Base question tensors are
precomputed for everyone. Application I/O and planning probes are
outside these timings. The two loops have different GPU load patterns.
Both frozen replays agree on decisions, masks, accepted counts and
stress hits. The p95 limits of twice V0 are 1.401 and 1.509 ms.
Both E5 and the corrected 344k exceed both limits.

Paired bootstrap intervals use 10,000 resamples within workflows,
averaging seeds for each dossier first. Temporal gains 13.00 points
against V0 (95% interval +9.83 to +16.17). Its difference from
Continued is -0.17 points (-1.17 to +0.83). Combined differs from
Continued by -0.42 points (-1.75 to +0.92). The direct three-horizon
head gains 0.08 points over matched continuation (-0.33 to +0.50).
These exploratory comparisons do not establish an improvement on the
starting compact. The same test set has been reused across studies.

## Training and business counterexamples

All five new arms start from Continued. Each sees the same scheduled
343,940 windows of loans, fines and incidents, with 673 updates and
48 typed decisions per update. Each keeps the temperature-2 posterior
of the corrected 344k and the original supervised objective. The
teacher is absent at compact inference. Training steps and examples
match across arms. Extra heads and teacher computations cost more.

- Matched continuation retains the 850,385-parameter one-pair network.
- Three horizons shares the first predictor's 128-wide hidden layer
  and adds two 384-dimensional outputs, for 949,457 parameters.
  Each horizon targets a pair of completed activities. The normalized
  weighted sum of the three vectors informs the joint decision.
  Horizon weights are 1, 0.5 and 0.25. Missing labels contribute zero.
- Temporal adds imitation of the frozen 344k's free-running states,
  changes between consecutive states, and training-only status and
  relation embeddings. The teacher feeds back its own predicted pair.
- Augmented replaces 16 of 48 typed inputs with a current record and
  obsolete evidence from another training record in the same workflow
  with different answers. It alternates two archive markers and key
  orders and retains the current label and clean teacher distribution.
- Combined applies both modifications to Three horizons.

Metadata adds top-level archive fields. Authored stress covers 96
variations of 12 scenarios per seed. Combined gets 16/288, up from
11/288 for Continued, with 33/288 for the corrected 344k and 55/288
for E5. The small scenario set limits interpretation.

A separate paired probe modifies the 400 official test contexts.
Order reverses dictionary keys recursively and preserves array order.
Noise adds an irrelevant log reference inside the most recent record.
Archive adds obsolete evidence using a new marker and reversed keys.
Labels are used to choose a different-label partner within this
test split only. Only context content from the partner enters the
input. These are synthetic perturbations of the same dossiers.
Changed counts any different predicted tuple. Lost and gained count
transitions between exact and incorrect decisions on Archive.

| Model | Order % | Changed % | Noise % | Changed % | Archive % | Changed % | Lost | Gained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 0.00 | 4.25 | 0.17 | 4.25 | 0.17 | 0 | 0 |
| Conditional E5 | 19.67 | 0.00 | 18.42 | 34.33 | 17.58 | 51.83 | 95 | 70 |
| 344k correction | 19.33 | 0.00 | 16.33 | 40.25 | 15.00 | 50.50 | 92 | 40 |
| Continued | 17.42 | 0.00 | 16.58 | 36.00 | 14.83 | 47.50 | 81 | 50 |
| Matched continuation | 17.08 | 0.00 | 15.33 | 36.75 | 14.92 | 47.58 | 78 | 52 |
| Three horizons | 17.17 | 0.00 | 15.67 | 36.33 | 15.08 | 47.92 | 77 | 52 |
| Temporal | 17.25 | 0.00 | 15.42 | 36.67 | 15.00 | 46.83 | 78 | 51 |
| Augmented | 17.00 | 0.00 | 15.83 | 32.00 | 15.33 | 43.08 | 69 | 49 |
| Combined | 17.00 | 0.00 | 15.92 | 30.58 | 15.58 | 42.92 | 65 | 48 |

The zero change under key permutation reflects canonical serialization.
The unit tests also permute the valid tuple table and its bias.
Under Archive, Combined loses 65 clean successes compared with 81
for Continued. It still changes 42.92% of its predictions. V0's
stability coexists with low clean accuracy.

## Forecasts and temporal planning

Use the chronological loan cohort. Horizons one, two and three
have 1,195, 1,078 and 917 available labels per seed. Unknown pairs
count as misses. Complete requires all three predictions to match
on the 917 complete cases. The 344k, Continued and matched control
feed predictions back. Direct heads forecast all three pairs from
the observed prefix without future labels. Decision residuals are
excluded from this probe.

| Model | First pair % | Second pair % | Third pair % | Complete % |
| --- | ---: | ---: | ---: | ---: |
| 344k greedy | 75.06 | 62.55 | 34.53 | 29.37 |
| Continued | 76.18 | 62.74 | 34.68 | 28.90 |
| Matched continuation | 76.21 | 62.83 | 34.71 | 28.93 |
| Three horizons | 76.21 | 59.43 | 33.59 | 24.75 |
| Temporal | 76.21 | 60.54 | 34.68 | 26.90 |
| Augmented | 76.18 | 59.37 | 34.39 | 23.74 |
| Combined | 76.18 | 62.74 | 34.71 | 28.72 |

The direct head alone loses complete trajectories. In an exploratory
decode after the initial comparison, maximize summed horizon logits
over 1,584 complete training paths. These cover 914 of the 917
complete test paths counting repetitions. Complete accuracy reaches
28.72% for Three horizons and Augmented and 28.90% for Temporal and
Combined. This decode is specific to the loan experiment and stays
outside the timed decision path.

Freeze each encoder and use the same extended multilingual resolver
and host safeguards as the previous study. Nine standard views contain
384 examples each per seed. Reversal has 768 repeated cases and
conflicts including simultaneous updates have 4,992. Report
accuracy before abstention and counts retained before and after the
resolver veto. The resolver uses external semantic embeddings here.

| Encoder | Nine views % | Reversal % | Kept | Wrong kept | After veto | Conflicts kept | After veto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 344k encoder | 75.56 | 100.00 | 128 | 0 | 0 | 0 | 0 |
| Continued | 54.51 | 87.50 | 0 | 0 | 0 | 0 | 0 |
| Matched continuation | 50.46 | 87.50 | 0 | 0 | 0 | 0 | 0 |
| Three horizons | 50.23 | 87.50 | 0 | 0 | 0 | 0 | 0 |
| Temporal | 59.68 | 90.89 | 0 | 0 | 0 | 0 | 0 |
| Augmented | 52.96 | 87.50 | 0 | 0 | 0 | 0 | 0 |
| Combined | 58.04 | 86.59 | 0 | 0 | 0 | 0 | 0 |

Temporal recovers 9.45 points over Three horizons across nine views,
but trails the 344k encoder by 15.88 points. No reverse decision
survives the host veto. Zero conflict errors reflect abstention.

## Risk and partial decisions

Use the [previous calibration procedure](repair-results.md).
V0 and conditional E5 use validation alone. For the native arms,
interpolate a five-fold out-of-fold proxy with validation-fitted
coefficients. Choose separate weights for joint and field scores
by cross-validation on validation only. The proxy uses other
networks trained from scratch. It cannot provide independent
risk observations for a model trained on all 1,000 dossiers.

The joint Brier limit is V0 plus 0.01, or 0.0490. All candidates
miss it. Brier depends on the prevalence of success. For context,
compare the frozen joint score against each model's own constant
validation success rate. Skill is one minus the ratio of summed
Brier scores over seeds. Positive values improve on that constant.
Bias is mean confidence minus observed success in percentage points.
These diagnostics leave the existing gate unchanged.

Fit a separate error estimator for marginal probabilities of at
least 0.90 with penalized residuals around the common error model.
Compare validation alone to pooling the proxy's 1,000 predictions
and 100 validation observations. The last columns count incorrect
fields among fields scored at least 0.95. This diagnostic cutoff
does not authorize any action.

| Model | Constant Brier | Skill % | Bias pp | Tail field Brier | Pooled | Errors / high | Pooled errors / high |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0.0406 | 3.97 | 0.54 | 0.2296 | n/a | 10 / 50 | n/a |
| Conditional E5 | 0.1599 | 4.52 | 3.76 | 0.2087 | n/a | 59 / 516 | n/a |
| 344k correction | 0.1563 | 3.08 | -0.75 | 0.2145 | 0.2276 | 36 / 344 | 0 / 0 |
| Continued | 0.1474 | 9.71 | 3.33 | 0.2233 | 0.2225 | 15 / 160 | 0 / 0 |
| Matched continuation | 0.1457 | 10.26 | 3.88 | 0.2215 | 0.2220 | 15 / 199 | 0 / 0 |
| Three horizons | 0.1464 | 9.97 | 3.77 | 0.2218 | 0.2221 | 18 / 202 | 0 / 0 |
| Temporal | 0.1474 | 9.87 | 3.83 | 0.2234 | 0.2226 | 20 / 221 | 0 / 0 |
| Augmented | 0.1460 | 11.68 | 3.05 | 0.2207 | 0.2226 | 16 / 199 | 0 / 0 |
| Combined | 0.1449 | 10.89 | 2.26 | 0.2203 | 0.2229 | 16 / 211 | 0 / 0 |

The pooled estimator produces no high-confidence fields. The
validation-only estimator still makes 16 errors among 211 such
fields on Combined. In the deployed calibration comparison the
corresponding count is 6/99, with four affected dossiers out of 82.
None of the frozen policies passes the risk check, including V0.
Both replays return zero certified tuples and zero certified fields.

### Independent larger risk cohorts

For each seed retrain native and distilled compact proxies from
scratch on 600 training dossiers, including priors and soft labels.
Keep duplicate contexts together. Reserve two folds of 200 each.
Add both to the official risk cohort or add one to validation and
one to risk. This supplementary experiment changes the training
population. Its results cannot certify the full models.

Check joint confidence, all eligible fields and the single best
field separately. For partial decisions, count a dossier once and
fail it if any returned field is wrong. Use exact one-sided binomial
upper bounds with Bonferroni correction across four thresholds for
each frozen policy. Partial thresholds are 0.80, 0.90, 0.95 and 0.99.
The last column reports the smallest tail-estimator upper bound
observed across seeds, thresholds and both output modes, for
diagnosis only. The required upper bound is at most 5%.

| Proxy | Validation | Risk | Joint Brier | Field Brier | Tail Brier | Errors / high | Tail errors / high | Min upper % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | 100 | 100 | 0.1091 | 0.2313 | 0.2321 | 10 / 85 | 12 / 95 | 31.03 |
| native | 100 | 500 | 0.1091 | 0.2313 | 0.2321 | 10 / 85 | 12 / 95 | 20.6 |
| native | 300 | 300 | 0.1059 | 0.2263 | 0.2274 | 1 / 18 | 0 / 29 | 22.14 |
| compact | 100 | 100 | 0.1190 | 0.2294 | 0.2308 | 17 / 114 | 21 / 162 | 26.32 |
| compact | 100 | 500 | 0.1190 | 0.2294 | 0.2308 | 17 / 114 | 21 / 162 | 18.04 |
| compact | 300 | 300 | 0.1160 | 0.2224 | 0.2235 | 1 / 23 | 2 / 23 | 20.81 |

Enlarging validation improves field Brier for both proxies.
Enlarging risk alone leaves the fitted forecasts unchanged. No
setting certifies a nonempty output. Even zero observed errors on
29 high-scoring test fields cannot establish the required bound.

## Process transfer

Freeze the encoder and forecast features and train fresh readouts
for 320 steps per process. Use chronological cohorts of 1,403 loans,
1,215 international and 2,422 domestic trips and 1,692 payments.
Measure the next activity pair within 48 hours including empty slots.
Keep separate earlier risk cohorts and correct for four processes.

| Features | Loans % | International % | Domestic % | Payments % | Loans coverage % | Loan errors / accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 72.32 | 50.78 | 56.73 | 56.19 | 49.94 | 9 / 2,102 |
| One-hot | 75.62 | 53.53 | 57.29 | 56.13 | 53.79 | 3 / 2,264 |
| E5 | 74.89 | 52.15 | 54.86 | 56.23 | 52.58 | 1 / 2,213 |
| 344k greedy | 75.41 | 52.84 | 55.42 | 55.93 | 53.60 | 0 / 2,256 |
| Continued | 75.43 | 53.33 | 57.25 | 55.91 | 53.86 | 0 / 2,267 |
| Matched continuation | 75.48 | 53.25 | 57.54 | 55.95 | 53.98 | 0 / 2,272 |
| Three horizons | 75.48 | 53.28 | 57.27 | 55.91 | 53.53 | 0 / 2,253 |
| Temporal | 75.53 | 53.03 | 57.16 | 55.44 | 53.77 | 0 / 2,263 |
| Augmented | 75.58 | 53.00 | 57.42 | 55.89 | 53.86 | 0 / 2,267 |
| Combined | 75.50 | 53.17 | 57.21 | 55.93 | 53.77 | 0 / 2,263 |

Only loans receive certified forecasts. Combined accepts 2,263
repeated forecasts including 345 empty pairs with zero observed
errors. This separate process task cannot qualify five-field
decisions.

## Reproduction

Prepare the [previous checkpoints and caches](repair-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2.
Run sequentially on CUDA. Keep local runs, weights and policies
out of Git. The report checks both replays without changing the
default.

```sh
python scripts/jointcast_fit.py data/typed_decisions
python scripts/jointcast_official.py data/typed_decisions > runs/jointcast/official.txt
python scripts/jointcast_official.py data/typed_decisions --replay > runs/jointcast/replay.txt
python scripts/jointcast_official.py data/typed_decisions --replay > runs/jointcast/repeat.txt
python scripts/jointcast_report.py
python scripts/jointcast_stress.py data/typed_decisions
python scripts/jointcast_transfer.py data/typed_decisions
python scripts/jointcast_transfer.py data/typed_decisions --support
python scripts/jointcast_transfer.py --memory
python scripts/jointcast_risk.py data/typed_decisions --official
python scripts/jointcast_risk.py data/typed_decisions
pytest -q tests/test_jointcast.py tests/test_repair.py tests/test_relay.py
```
