# Contextual distillation, selective E5 and observed business trajectories

Keep V0 as the default. Keep [adaptive E5 and the native decision
student](delta-results.md) as experimental references. The new
contextual model improves several transfer diagnostics. None of the
models qualifies for automatic five-field decisions.

## Official replay

On an RTX 4080 SUPER, preserve the official split of 1,000 training,
100 validation, 100 risk and 400 test cases. Reuse the same 400 dossiers
for seeds 17, 29 and 41. Exact requires five correct fields. The table
averages per-seed metrics. Prepack common inputs, routing descriptors,
native trigrams and E5 vectors. Rotate graph order after 32 warmups.
Include host dispatch, graph copies and CPU readback. Every base graph
matches eager inference and every routed output matches the chosen arm.

| Model | E5 calls % | Exact % | Field % | Median ms | p95 ms | Brier | Metadata % | Stress % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0 | 4.25 | 47.73 | 0.360 | 0.596 | 0.0406 | — | — |
| Conditional E5 | 100 | **19.67** | **64.72** | 0.643 | 0.919 | 0.1507 | 19.25 | 19.10 |
| E5 with memory | 100 | 19.25 | 64.62 | 0.697 | 0.996 | 0.1490 | 18.83 | 9.72 |
| Adaptive E5 | 100 | 19.33 | 64.37 | 0.677 | 0.976 | 0.1480 | 19.67 | 19.10 |
| Native decision | 0 | 17.25 | 62.13 | 0.678 | 0.989 | 0.1428 | 17.08 | 13.89 |
| Native contextual | 0 | 17.92 | 62.50 | 0.708 | 0.981 | 0.1476 | 17.42 | 10.76 |
| Native temporal | 0 | 17.92 | 62.43 | 0.709 | 1.030 | 0.1479 | 17.58 | 9.38 |
| Decision or adaptive E5 | 20.67 | 18.00 | 63.72 | 0.678 | 0.929 | 0.1411 | 18.08 | 19.10 |
| Contextual or adaptive E5 | 19.83 | 18.58 | 63.60 | 0.705 | 0.964 | 0.1480 | 18.08 | 14.93 |
| Temporal or adaptive E5 | 19.83 | 18.58 | 63.57 | 0.702 | 0.994 | 0.1489 | 18.17 | 13.54 |
| Decision or adaptive E5, tight budget | 3.75 | 17.08 | 62.32 | 0.679 | 0.924 | 0.1397 | 17.42 | 16.67 |

Metadata adds archival fields to test dossiers. Stress covers 96 authored
variations of 12 scenarios with hypothetical labels. The interval for
contextual versus decision is −0.75 to +2.08 percentage points. Temporal
versus contextual spans −0.67 to +0.67. Temporal routing versus adaptive
E5 spans −2.67 to +1.08. Adaptive E5 versus V0 spans +11.58 to +18.67.
Use 10,000 paired bootstrap resamples within workflows after averaging
seed repeats per dossier. Repeated test use, multiple comparisons and
the extra tight-budget and contextual routes introduced after the first
run make these exploratory.

The 5% one-sided error bound fails for every seed and arm including V0
on the separate risk split. Correct for four thresholds of 0, 0.1, 0.25
and 0.5. Certified coverage is zero and accepted error is undefined.
Joint Brier also exceeds the pilot limit of V0 + 0.01 for every alternative.
This score depends on the underlying exact success rate.

## Encoder and routing

Freeze the 611,008-parameter decision student and train a 39,248-parameter
adapter. Pool the ordered byte trigrams into 16 blocks. Mix each block
with its predecessor and a position vector, then attend with a query
from the full segment. Add the result before vector normalization.
Both variants see the same draws over 400 updates per seed. Distill
E5 vectors and both joint posteriors, and classify training statuses.
Each update samples 32 training dossiers, 64 short inputs and 48 triples.
The temporal arm also learns the updated status distribution, relation
and simultaneous conflict using corrections, withdrawals and retrospective
statements. The binary withdrawal exercise assumes inversion. In actual
host histories a withdrawal leaves the field unknown.

For each native encoder, fit a ridge regression on validation log
probability gain from adaptive E5, clipped to one nat in either direction.
Inputs are workflow, evidence of changes, three segment lengths, endpoint
word overlap, digit ratio and non-ASCII ratio. Require predicted gain
above 0.02 and limit positive routing to the top 20% of validation
scores, or 2% for the tight budget. The share can drift on test. Choose
one encoder before inference. E5 then follows the earlier memory policy.
There is no oracle selection from test predictions.

### Single requests with live semantic encoding

Rerun the same 400 cases for all three seeds with 32 warmups. Keep
the common NCM inputs prepared. Include semantic string extraction,
routing descriptors when needed, tokenization, live encoding, prediction
and readback. The native path uses pinned staging. E5 uses a 160-token
graph. Each live decision matched its prepacked counterpart. The GPU
was shared. The V0 p95 ranged from 0.558 to 0.799 ms between seeds.

| Model | Median ms | p95 ms |
| --- | ---: | ---: |
| V0 | 0.374 | 0.682 |
| Adaptive E5 | 3.670 | 4.301 |
| Native decision | 0.786 | 1.152 |
| Native contextual | 0.810 | 1.172 |
| Native temporal | 0.806 | 1.170 |
| Decision or adaptive E5 | 0.905 | 3.850 |
| Contextual or adaptive E5 | 0.933 | 3.889 |
| Temporal or adaptive E5 | 0.926 | 3.861 |
| Decision or adaptive E5, tight budget | 0.864 | 1.499 |

Routing saves E5 work on typical requests. The slowest 5% still include
E5 requests at the usual budget. The tighter validation budget yields
6, 20 and 19 E5 calls per 400 test cases, and still exceeds twice the
mean V0 p95. The standalone native models stay within that latency
budget in this run.

## Temporal transfer

| Plan accuracy before abstention % | Decision | Contextual | Temporal |
| --- | ---: | ---: | ---: |
| Nine previous views | 73.87 | **77.22** | 75.93 |
| Negations | 100 | 100 | 100 |
| French corrections | 81.16 | 86.89 | 83.33 |
| Revocations | 92.06 | 91.67 | 91.67 |
| Retrospective statements | 91.67 | 91.67 | 91.67 |
| Separate temporal probes | 94.63 | 94.30 | 94.34 |

On the nine simulated views, the legacy confidence rule accepts 192
errors in 2,066 decisions for the original student, 336 in 3,470 for
contextual and 338 in 3,471 for temporal. It accepts 128, 128 and 192
of 4,992 contradictory presentations respectively. Requiring host
resolution for every parsed multi-event statement rejects all those
contradictions. The static errors remain. Do not transfer that rule
to the new encoders. These diagnostics use the earlier controlled grammar.

## Independent business process calibration

Use Boudewijn van Dongen's [BPI Challenge 2012, version 1, 4TU.ResearchData](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f).
The public loan application log contains 13,087 traces. Consume only
completed activity names and timestamps. Forecast logged events,
without making or recommending any lending decision.

Use one forecast per eligible trace at the sixth completed event.
Include all observations tied at that timestamp and retain the last
six. The three input strings each contain two consecutive activities.
Add five log elapsed times. Predict the next two completed activities
strictly after the cutoff within 48 hours, padding missing events with
a separate label. Preserve log order for ties in the future. Exclude
short traces and windows crossing a partition boundary. No trace enters
two splits. Use UTC for partition dates.

| Period | Purpose | Cases |
| --- | --- | ---: |
| October and November 2011 | Train joint heads | 2,730 |
| December 2011 | Fit confidence and process router | 1,100 |
| January 2012 | Choose risk threshold | 1,399 |
| February 2012 | Evaluate frozen predictors | 1,403 |

The 29 output pairs come solely from training. Two unknown pairs in
February count as errors. Cache frozen representations of the observed
activity pairs and train identical classification heads for 320 updates
of 96 examples. V0 uses mean-pooled byte encoder states padded to 384
dimensions. The one-hot control codes the training vocabulary with zero
for unknown inputs. The last-activity control uses conditional training
frequencies. Fit logistic confidence on the highest probability, margin
and entropy. Select on January only with the corrected grid 0.80, 0.90,
0.95 and 0.98. The process-specific routing replay estimates gain using
elapsed times on December cases with known targets. It chooses E5 only
3 times in 4,209 seed repeats. This is a separate transfer experiment
with newly trained heads. It cannot qualify the official models.

| Model | Exact % | Coverage % | Errors / accepted | Worst upper bound % |
| --- | ---: | ---: | ---: | ---: |
| Last activity | 65.43 | 26.37 | 5 / 370 | 2.82 |
| V0 encoder | 72.32 | 50.30 | 13 / 2,117 | 1.76 |
| One-hot control | **75.62** | **54.27** | 6 / 2,284 | 1.01 |
| E5 | 74.89 | 53.17 | 3 / 2,238 | 1.05 |
| Native decision | 75.32 | 53.86 | **0 / 2,267** | 0.40 |
| Native contextual | 75.05 | 53.84 | 4 / 2,266 | 1.19 |
| Native temporal | 75.05 | 53.91 | 4 / 2,269 | 1.19 |
| Temporal or E5 | 75.03 | 53.93 | 5 / 2,270 | 1.36 |

The deterministic frequency control runs once. All other counts sum
three repeats of the same February cases. Report nominal one-sided
95% binomial upper bounds per seed, taking the worst, without assuming
independence between repeats. Of the native decision accepts, 345
predict two empty slots. The one-hot result suggests that process
regularity explains much of the accuracy. These figures do not establish
performance on other processes, months or free-text business decisions.

## Reproduction

Prepare the [previous checkpoints and caches](delta-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2. Download
the original BPI_Challenge_2012.xes.gz file from the linked record to
runs/cascade/bpi.xes.gz. The loader verifies its SHA-256. Keep downloads,
logs and fitted weights outside version control. Run sequentially on CUDA.

```sh
python scripts/cascade_fit.py data/typed_decisions
python scripts/cascade_transfer.py
python scripts/cascade_bpi.py runs/cascade/bpi.xes.gz
python scripts/cascade_official.py data/typed_decisions
python scripts/cascade_official.py data/typed_decisions --live-only
```
