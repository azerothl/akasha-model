# Adaptive memory, decision distillation and incremental updates

Keep V0 as the default. Keep the [conditional NCM with E5](history-results.md)
as the accuracy reference and test the stricter risk policy only on
timestamped histories. All experiments are offline. No real actions run.

## Official comparison

Use an RTX 4080 SUPER and seeds 17, 29 and 41. Preserve the official
1,000 training, 100 validation, 100 risk and 400 test cases. The same
dossiers repeat across seeds. Exact requires all five decisions. The
table reports means of per-seed metrics. CUDA Graphs use prepared
inputs, cached E5 vectors or prepared native trigram IDs. Timing includes
dispatch, graph copies and CPU readback. Rotate arm order per request
after 32 warmups. Check each graph against eager on all test cases and
each adaptive output against the selected branch.

| Model | Exact % | Field % | Median ms | p95 ms | Brier | Metadata % | Stress % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.351 | 0.561 | 0.0406 | — | — |
| Conditional | 16.75 | 59.65 | 0.604 | 0.829 | 0.1294 | 16.58 | 13.19 |
| Conditional + E5 | **19.67** | **64.72** | 0.638 | 0.902 | 0.1507 | 19.25 | 19.10 |
| E5 with memory | 19.25 | 64.62 | 0.686 | 0.928 | 0.1490 | 18.83 | 9.72 |
| E5 with event rule | 19.25 | 64.38 | 0.675 | 0.926 | 0.1500 | 19.08 | 19.10 |
| Adaptive E5 | 19.33 | 64.37 | 0.646 | 0.891 | 0.1480 | 19.67 | 19.10 |
| Previous native with its memory head | 17.75 | 62.12 | 0.694 | 0.949 | 0.1369 | 16.83 | 10.07 |
| Continued native control | 16.67 | 61.95 | 0.658 | 0.906 | 0.1444 | 17.17 | 12.15 |
| Decision student | 17.25 | 62.13 | 0.658 | 0.928 | 0.1428 | 17.08 | 13.89 |
| Decision student with memory | 16.75 | 62.12 | 0.699 | 0.940 | 0.1441 | 17.00 | 10.42 |
| Adaptive decision student | 17.17 | 62.08 | 0.667 | 0.925 | 0.1457 | 16.75 | 13.89 |

Metadata adds archival fields to the test set. Stress uses 96 authored
variations of 12 scenarios with hypothetical labels. V0 was timed on
the official test only. Brier compares joint probability with exact
success and is sensitive to different base rates. Every candidate exceeds
the pilot allowance of V0 + 0.01. No arm including V0 qualifies on the
independent risk grid of 0, 0.1, 0.25 and 0.5 under the corrected one-sided
5% error bound. Certified coverage is zero and accepted error is undefined.

### Routing before graph replay

Mark a dossier eligible when its first and last messages differ, delivery
date and payment status coexist, or an alert follows prior alerts.
The latter two are proxies. Official dossiers have no post-action
observations. The event rule selects memory on 233 of 400 dossiers.
The adaptive rule also requires a validation gain per workflow and encoder.
Require at least five eligible cases and a total log probability gain on
correct tuples above 0.01 times the eligible count plus five pseudo-cases.
Freeze that choice before risk and test. Only the chosen branch executes.
Adaptive E5 uses memory on 141, 146 and 92 dossiers (31.58% overall).
The native version uses it on 87, 0 and 179. No recipe removes the need
to encode the three segments on a fresh dossier.

Paired 95% bootstrap intervals use 10,000 resamples within workflows,
averaging seeds per dossier first. E5 gains 15.42 points over V0
[12.00, 19.00]. Adaptive E5 changes accuracy by −0.33 points against
plain E5 [−1.25, 0.58]. The decision student gains 0.58 points over
its control [−1.17, 2.25] and loses 2.42 against E5 [−4.75, −0.17].
Repeated test use and multiple comparisons make these exploratory.

### Distillation

Continue the same 611,008-parameter student for 400 updates per seed.
Each step samples 32 training dossiers from one workflow, 64 short
training examples, 48 status entries and the training connectors. The
control receives the same draws and updates with cosine and contrastive
loss. The decision arm additionally matches both frozen E5 joint
posteriors by KL divergence, classifies status and relation, and
separates paired opposites. This adds computation per update. Both
use the frozen E5 readout heads at inference with native vectors.
No E5 model is needed for native inference.

| Offline optimal plans % | Previous student | Control | Decision |
| --- | ---: | ---: | ---: |
| Nine previous views | 69.09 | 71.40 | 73.87 |
| Negations | 83.33 | 100 | 100 |
| French corrections | 90.02 | 86.02 | 81.16 |
| Separate temporal probes | 97.30 | 96.13 | 94.63 |
| New mixed histories, complete snapshots | 77.56 | 76.78 | 85.28 |

The previous E5 result on the nine views was 91.24%. Reusing the legacy
text confidence rule with the decision student accepts 192 incorrect
French paraphrases out of 2,066 accepted presentations across the nine
views. It also accepts 128 of 4,992 contradictory presentations before
requiring host resolution. Requiring resolution of every parsed change
rejects all contradictions but leaves the 192 static mistakes. These
probes use a controlled grammar. Avoid reusing that confidence rule.

## Live encoding and incremental updates

On seed 17 rotate four paths over all 400 official dossiers. Include
semantic string extraction, tokenization, transfer, encoding, final
decision and readback. The common NCM inputs remain prepared. E5 uses
a second CUDA graph with a fixed 160-token width and an additive attention
mask checked against the regular model. All cached and live E5 decisions
match. Both native packers reproduce all reference trigram IDs.

| Path | Median ms | p95 ms | p95 ms during another GPU run |
| --- | ---: | ---: | ---: |
| V0 | 0.360 | 0.621 | 0.718 |
| Conditional + E5 | 3.482 | 4.107 | 5.674 |
| Decision student | 0.948 | 1.363 | 1.847 |
| Decision student with vectorized packing and pinned staging | 0.762 | 1.150 | 1.454 |

The last native path is within twice V0 on the separate run and slightly
above that limit under contention. Neither run establishes a sub-ms p95.
The device was shared. Avoid attributing cross-session timing changes
entirely to code.

For streaming snapshots use the previous host resolution semantics.
Keep one encoder cache per dossier and frozen encoder. Evict removed,
withdrawn, expired, disputed and replaced values before requesting new
vectors. Never reuse a graph output buffer directly as a persistent
embedding. The host still owns the event log and its provenance.

Generate ten streams each of 8, 16 and 32 snapshots. Start with three
values, then change one per update. Exclude the first stream per length
and the initial snapshots. Compare full and incremental encoding through
the same plan dispatcher on 477 updates per encoder. Include semantic
packing, graph inference and readback with resolved snapshots, prepared
base inputs and no selective abstention. No plan changed.

| Encoder | Full p95 ms | Incremental p95 ms | Maximum absolute vector difference |
| --- | ---: | ---: | ---: |
| E5 | 2.568 | 1.961 | 7.46e-8 |
| Decision student | 1.275 | 1.265 | 4.48e-8 |

E5 benefits from reusing unchanged vectors. Native latency changes little
and regressed slightly under contention (1.547 to 1.563 ms).

## Risk under language and workflow shift

Keep the simulated host veto and reject incomplete snapshots. Each group
contains 960 histories with 600 complete snapshots. The simulator still
has eight underlying states, three status fields, eight fault strata and
a shared transition rule. Workflow identifiers and phrase changes do
not represent independent real business processes.

First fit logistic risk with regret, retrieval evidence, semantic category
coverage and certainty. Use three language groups with some shared
English vocabulary. Select the most permissive qualifying confidence
from 0.80, 0.90, 0.95 and 0.98. Correct for all thresholds and groups.
This version made 172 errors on 1,627 accepts on the previous mixed test.

After observing that failure, add a separate mixed-language group to
both fitting and calibration (3,840 histories each). Keep the lower
confidence from the old and new risk estimators where both are available.
Reject missing semantic categories when the weakest category has maximum
support below 0.5. Require a one-sided binomial upper bound of at most
5% in every calibration group with tail probability 0.05 / 16 over four
groups and four fixed thresholds (0.95, 0.98, 0.99, 0.995). E5 selects
0.95 on every seed. All three native versions abstain entirely under this
rule. Their accepted error is undefined.

| E5 evaluation | Accepted / presentations | Errors | Error % | Worst per-seed upper bound % |
| --- | ---: | ---: | ---: | ---: |
| Three new language groups | 3,769 / 8,640 | 0 | 0 | 0.96 |
| Previous mixed test | 1,066 / 2,880 | 13 | 1.22 | 4.99 |
| Previous confirmation | 1,280 / 2,880 | 17 | 1.33 | 4.35 |
| Fresh mixed holdout | 951 / 2,880 | 24 | 2.52 | 4.61 |

On the fresh set the previous estimator at 0.95 accepted 1,374 with
79 errors (5.75%). The stricter policy reduces coverage from 47.71%
to 33.02%. Per-seed counts are 7/302, 9/337 and 8/312. The 960 held
histories are repeated across seeds. Report nominal one-sided 95% bounds
per group and seed, with no simultaneous guarantee across tests. The
simulator result cannot qualify the five-field model for production.

## Reproduction

Prepare [history checkpoints and caches](history-results.md#reproduction)
including the earlier risk fits. Use the repository on PYTHONPATH, two
OpenMP threads and CUDA. Run sequentially. New weights stay under runs/delta.

```sh
python scripts/delta_fit.py data/typed_decisions
python scripts/delta_official.py data/typed_decisions
python scripts/delta_risk.py
python scripts/delta_transfer.py
python scripts/delta_latency.py data/typed_decisions
```
