# Full-pass NCM, temporal contradictions and selective distillation

Keep V0 as the default. The strongest native variant reaches 18.50%
exact accuracy at 1.236 ms p95. The previous joint route reaches 18.83%
at 3.823 ms. All models fail the 5% risk criterion on the independent
typed-decision split. The loans experiment supports a narrower use of
abstention with a separately trained head.

## Official comparison

Use the [previous protocol](stream-results.md) on an RTX 4080 SUPER.
Keep 1,000 training, 100 validation, 100 risk and 400 test cases, with
seeds 17, 29 and 41. Report the mean of per-seed metrics. Exact requires
five correct fields before abstention. Graph p95 includes copies and CPU
readback on prepacked inputs. Live median and p95 also include semantic
encoding, routing descriptors, calibration and abstention. Common inputs
remain prepacked. Rotate order after 32 warmups. Check eager versus
CUDA Graph outputs and cached versus live dispatch and decisions.
Confidence and acceptance must agree for batch and single-request replay.

| Model | E5 % | Exact % | Field % | Graph p95 ms | Live median ms | Live p95 ms | Calibrated Brier | Metadata % | Stress % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0 | 4.25 | 47.73 | 0.659 | 0.463 | 0.746 | 0.0390 | — | — |
| Conditional E5 | 100 | **19.67** | **64.72** | 1.107 | 3.552 | 4.075 | 0.1527 | 19.25 | 19.10 |
| E5 with memory | 100 | 19.25 | 64.62 | 1.178 | 3.556 | 4.079 | 0.1524 | 18.83 | 9.72 |
| Adaptive E5 | 100 | 19.33 | 64.37 | 1.122 | 3.560 | 4.075 | 0.1530 | 19.67 | 19.10 |
| Decision | 0 | 17.25 | 62.13 | 1.107 | 0.915 | 1.263 | 0.1389 | 17.08 | 13.89 |
| Previous joint | 0 | 17.75 | 62.57 | 1.170 | 0.919 | 1.317 | 0.1406 | 18.42 | 10.42 |
| Scale | 0 | 18.50 | 62.50 | 1.187 | 0.909 | 1.236 | 0.1458 | 18.25 | 9.72 |
| Order | 0 | 18.25 | 62.40 | 1.200 | 0.908 | 1.298 | 0.1435 | 18.50 | 10.42 |
| Gain | 0 | 17.67 | 62.32 | 1.202 | 0.904 | 1.312 | 0.1420 | 17.25 | 9.72 |
| Compact | 0 | 17.83 | 62.57 | 1.124 | 0.860 | 1.221 | 0.1379 | 17.50 | 12.85 |
| Previous joint or E5 | 21.08 | 18.83 | 64.05 | 1.162 | 1.119 | 3.823 | 0.1513 | 19.00 | 17.71 |
| Gain or E5 | 18.50 | 18.33 | 63.30 | 1.167 | 1.076 | 3.788 | 0.1499 | 17.92 | 14.58 |
| Compact or E5 | 18.83 | 18.50 | 63.95 | 1.100 | 1.019 | 3.809 | 0.1469 | 18.17 | 16.67 |
| Previous joint or E5, capped | 1 | 17.67 | 62.60 | 1.181 | 0.995 | 1.421 | 0.1419 | 18.42 | 10.76 |
| Gain or E5, capped | 1 | 17.50 | 62.22 | 1.177 | 0.979 | 1.363 | 0.1419 | 17.17 | 9.72 |
| Compact or E5, capped | 1 | 17.92 | 62.63 | 1.124 | 0.933 | 1.355 | 0.1403 | 17.33 | 12.85 |

Metadata adds archive fields. Stress covers 96 variations of 12 authored
scenarios. Capped routes use a validation budget of twice V0 p95 and
at most four E5 calls per rolling 100 requests. The budget depends on
measured host and GPU timings. All three capped routes used E5 four times
per 400 test requests per seed. The previous run had different cutoffs.

Average the three paired differences per dossier and bootstrap 10,000
times within workflows. Exploratory 95% intervals in percentage points
include zero for Scale versus previous joint (+0.75, −0.33 to +1.83),
Compact versus Decision (+0.58, −0.50 to +1.75) and Gain routing versus
previous joint routing (−0.50, −1.67 to +0.58). Repeated use of the test
set and multiple comparisons limit interpretation.

After examining these results we tried routing Scale to adaptive E5.
This exploratory replay selected the native encoder using the test
results, so it needs confirmation on new data. Scale or E5 reached
18.83% exact and 63.80% per field with 219 E5 calls versus 253 for
the previous joint route. Both got 226 of 1,200 decisions right.
The paired interval for the difference was −1.17 to +1.08 points.
In this second replay, p95 was 3.816 ms for Scale or E5, 3.785 ms
for previous joint or E5, 1.272 ms for Scale and 0.762 ms for V0.
Scale or E5 dropped to 14.24% on stress versus 17.71% for the previous
route. The capped version made eight E5 calls and reached 18.25% exact
at 1.350 ms. Neither passed the confidence or risk checks.

The joint Brier limit is V0 plus 0.01. Every alternative exceeds it
before and after calibration. Brier also depends on the underlying
success rate. No raw or calibrated joint threshold and no field threshold
qualifies on the separate risk split. Certified coverage is zero and
accepted error is undefined. Even Scale's lowest adjusted upper bound
was 69.13% with one error in six accepted risk cases. The earlier
[minimum sample sizes](stream-results.md#routing-and-abstention) still
apply. The [official corpus](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/main)
supplies no extra independent split. Repeats and perturbed cases do not
increase the independent sample size.

## Training and ablations

Each run uses one shuffled pass without replacement over 38,854 loan,
254,660 traffic fine and 50,426 incident windows. The first two use the
[existing cutoffs](stream-results.md#forecasting-and-distillation).
For [BPI Challenge 2013 incidents](https://doi.org/10.4121/uuid:500573e6-accc-4b0c-9576-aa5468b10cee)
combine activity and lifecycle state from 7,554 traces, discarding
identifiers. Consume all observations at a tied instant. Encode three
ordered pairs and predict the two strictly later activities together
in a normalized 384-dimensional representation. Use contrast against
centered E5 target embeddings within each process.

The 343,940 windows yield 673 updates with process-specific batches
of up to 512, including each remainder. Replay 32 training dossiers
and 64 phrases per step. Use 48 pairs of opposite statuses and four
relation types per step. Match draws and update counts across the four
new variants. Compute differs by loss and encoder. Compared with the
previous 19,200 draws, the exposure, mix and update count all change.

- Scale continues the joint contextual adapter and its forecast head,
  retaining phrase alignment, multilingual contrast and posterior
  distillation from both E5 heads.
- Order adds paired corrections in both directions, retrospective
  statements, simultaneous contradictions and consistent controls.
  A withdrawal supervises relation recognition without asserting an
  opposite status. The existing binary memory still inverts an old
  status in its simulation. A host must resolve withdrawals.
- Gain adds weighted distillation and a margin over the original wrong
  choice. Use training labels only. Multiply the KL weight by four to
  seven for an E5 correction, and set it to zero for a regression.
  Other objectives still update shared parameters.
- Compact starts from the native decision student, retrains its encoder
  with the Gain objective and initializes the predictor from the previous
  joint checkpoint. It uses a lower encoder learning rate.

Across 1,200 test evaluations the plain E5 teacher got 81 cases right
where the previous native joint model failed. Scale recovered 9 of those
and Gain recovered 5. Scale gained 26 correct decisions overall while
losing 17 previously correct decisions. Gain gained 21 and lost 22.
Compact recovered 12 of 83 E5 corrections over Decision, gaining 29
correct decisions overall and losing 22.

## Controlled temporal probes

| Model | Optimal plan % | French update % | Reversal % | Revocation % | Errors / accepted plans | Accepted conflicts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision | 73.87 | 81.16 | 91.67 | 92.06 | 192 / 2,066 | 128 |
| Previous joint | 76.06 | 82.20 | 91.67 | 91.67 | 290 / 3,466 | 336 |
| Scale | 74.75 | 85.16 | 88.28 | 91.67 | 242 / 3,022 | 606 |
| Order | 74.46 | 84.20 | 86.07 | 91.67 | 248 / 3,074 | 416 |
| Gain | 74.15 | 80.56 | 91.67 | 91.67 | 290 / 3,309 | 492 |
| Compact | 72.67 | 82.12 | 91.67 | 91.67 | 193 / 2,778 | 507 |

The nine plan views have 384 cases each. Conflict probes contribute
4,992 evaluations across seeds. Order reduces conflict accepts versus
Scale, while still exceeding the previous joint count. The inherited
host rule blocks all these conflicts by withholding cases with parsed
changes pending resolution. It does not repair errors on static inputs.

## Transfer and per-process abstention

Reuse the [loan cohort](cascade-results.md) and [international travel
cohort](stream-results.md#transfer-and-failure-cases). Add the
[domestic declarations log](https://doi.org/10.4121/uuid:3f422315-ed9d-4882-891f-e180b5b4feb5)
with the same UTC boundaries as international travel. Forecast after
the third completed activity for this shorter process, padding the
history on the left. The other processes use six events. Exclude cases
whose 48-hour horizon reaches the next partition. The two travel logs
were excluded from pretraining. Loan pretraining uses only the training
period. Each encoder is frozen and each process gets a new supervised
head trained for 320 updates of 96 cases. Forecast variants add the
predicted 384-dimensional future as extra inputs, increasing capacity.

| Process | Train head | Fit confidence | Independent risk | Test | Unseen targets on test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loans | 2,730 | 1,100 | 1,399 | 1,403 | 2 |
| International | 3,167 | 1,091 | 846 | 1,215 | 10 |
| Domestic | 5,320 | 1,552 | 895 | 2,422 | 2 |

Fit a shared ridge logistic classifier with local intercepts and slopes
on the 3,743 confidence cases. Use top log odds, margin, entropy, two
elapsed times and the indicator for a predicted empty pair. Use 3,140
later cases to choose thresholds separately for each process, correcting
the one-sided 5% bound over three domains and four cutoffs (0.8, 0.9,
0.95 and 0.98) for each frozen predictor. Retain the original single-domain
scores for comparison in the output. The table uses shared calibration.
All accuracies below measure both next activities within 48 hours before
abstention. Unseen targets count as errors.

| Model | Loans % | International % | Domestic % | Loans coverage % | Loans errors / accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Last activity | 65.43 | 52.67 | 57.31 | — | — |
| One-hot | 75.62 | 53.53 | 57.29 | 53.74 | 3 / 2,262 |
| V0 | 72.32 | 50.78 | 56.73 | 49.96 | 10 / 2,103 |
| E5 | 74.89 | 52.15 | 54.86 | 52.60 | 1 / 2,214 |
| Decision | 75.31 | 52.92 | 55.19 | 53.39 | 0 / 2,247 |
| Previous joint | 75.20 | 52.67 | 55.08 | 53.29 | 0 / 2,243 |
| Previous joint + forecast | 75.31 | 52.98 | 55.12 | 53.60 | 0 / 2,256 |
| Scale | 75.22 | 52.65 | 55.11 | 53.36 | 1 / 2,246 |
| Scale + forecast | 75.36 | 52.65 | 57.40 | 53.72 | 0 / 2,261 |
| Order | 75.27 | 52.57 | 55.11 | 53.43 | 0 / 2,249 |
| Order + forecast | 75.46 | 52.57 | 57.39 | 53.74 | 0 / 2,262 |
| Gain | 75.27 | 52.67 | 54.98 | 53.41 | 0 / 2,248 |
| Gain + forecast | 75.46 | 52.73 | 57.50 | 53.60 | 0 / 2,256 |
| Compact | 75.29 | 52.92 | 54.87 | 53.58 | 0 / 2,255 |
| Compact + forecast | 75.53 | 52.98 | 55.11 | 53.55 | 0 / 2,254 |

The last-activity control predicts the most frequent training pair given
the final observed activity with global backoff. Repeated predictions
across seeds are correlated. For Compact with forecast, each seed
accepted 749 to 753 loans and the largest nominal one-sided 95% upper
test bound was 0.40%. Of 2,254 accepts, 340 predicted two empty slots.
Neither travel cohort passed any threshold for any model. These results
cannot certify typed decisions or automation across processes.

## Reproduction

Prepare the [previous checkpoints and caches](stream-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2. Keep the
original compressed 4TU files linked above at
`runs/scaleup/incidents.xes.gz` and `runs/scaleup/domestic.xes.gz`.
The loader verifies both digests. Keep data, model weights, policies and
logs outside version control. Run sequentially on CUDA. Replay loads
frozen validation policies. Refitting can change latency cutoffs.

```sh
python scripts/scaleup_fit.py data/typed_decisions
python scripts/scaleup_official.py data/typed_decisions
python scripts/scaleup_official.py data/typed_decisions --replay
python scripts/scaleup_transfer.py
python scripts/scaleup_official.py data/typed_decisions --probe
python scripts/scaleup_official.py data/typed_decisions --probe --replay
```
