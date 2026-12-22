# Learned planning utility and five-field compatibility

Keep V0 as the default. The existing joint NCM leads on official exact
matches. The experimental arms below evaluate separate parts of the
system. The official dossiers have no simulator state, so planning and
memory results do not count as official predictions.

## Official qualification

Use the [compact protocol](compact-results.md) with an RTX 4080 SUPER,
seeds 17, 29 and 41 and the unchanged 1,000 / 100 / 100 / 400 training,
validation, risk and test split. Interleave single-request CUDA graphs
after 32 warmups. Verify every timed prediction against eager execution.
Include device input copies and CPU readback, exclude packing and capture.
Average per-seed percentiles. The same dossiers repeat across seeds.

A network encodes each possible joint assignment of all five fields into
16 dimensions. Its dot product with a query from NCM codes, field
probabilities and the frozen split model's hidden state corrects the
joint score. Train with exact tuple cross entropy and a residual penalty
for 120 updates per schema. Cache the assignment table. Select strength
from 0, 0.25, 0.5 and 1 by validation cross entropy. Fit a logistic
correctness predictor on the same validation split using top probability,
margin, training support count, probability mass on unseen tuples,
disagreement with marginal predictions and change from the prior.
Reserve the risk split for certification. Brier scores measure squared
error against complete correctness, with lower values preferred.

| Predictor | Exact % | Field % | Median ms | p95 ms | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.350 | 0.578 | 0.0406 |
| Joint NCM | 15.75 | 60.47 | 0.559 | 0.786 | 0.1235 |
| Transition | 15.42 | 60.32 | 0.603 | 0.851 | 0.1479 |
| Official only | 14.08 | 60.00 | 0.590 | 0.857 | 0.1194 |
| Shared | 13.25 | 59.98 | 0.591 | 0.841 | 0.1151 |
| Contrastive | 13.50 | 59.82 | 0.592 | 0.857 | 0.1157 |
| Split compact | 14.42 | 60.72 | 0.597 | 0.877 | 0.1116 |
| Tuple energy | 14.42 | 59.55 | 0.599 | 0.894 | 0.1163 |
| Tuple energy with calibrated confidence | 14.42 | 59.55 | 0.634 | 0.898 | 0.1275 |
| Validation-selected per schema | 14.75 | 59.55 | 0.603 | 0.877 | 0.1293 |

Calibration worsens Brier for the same decisions. Comparisons across
different predictors also reflect differences in base accuracy. The
calibrated model fits the twofold latency budget but achieves 56, 58 and
59 complete matches versus 66, 63 and 60 for joint. At confidence 0.5
it keeps 11, 5 and 8 risk cases with 6, 0 and 4 errors. Even 0/5 gives
a corrected upper bound of 58.37%. No arm including V0 qualifies on
the fixed grid of 0, 0.1, 0.25 and 0.5 at the 5% one-sided error limit.
Official certified coverage is zero. Retain the existing host checks.

## Transfer and plan selection

Start from each frozen split checkpoint. Retrain its 215,520-parameter
trigram encoder on 6,528 English, French and Spanish status phrases,
4,096 unique short spans from the training shard of NCM TinyStories, and
81 synthetic contradictions. The status examples expand six meanings
with templates. They are not thousands of independent business concepts.
The auxiliary spans transfer frozen E5 representations of text fragments.
The decision backbone retains the previous multilevel NCM objective.

Use 480 updates of cosine alignment and prototype classification with
a uniform target over the six classes for contradictory phrases. The
preservation variant also penalizes drift from the previous 48 embeddings
and aligns new phrases with their original class centers. It was added
after observing forgetting on the familiar view, so comparisons on the
existing suite are exploratory. Spanish now has training examples. Held
phrases are disjoint as complete strings, with some shared vocabulary.

Freeze the encoder. On four training workflows generate 6,144 examples
per seed from 768 cases, four views and two corruption levels (0% and
35% of trigrams dropped). Score all four budgets against the simulator.
Train a 48-hidden-unit regression network for 320 updates to predict
incremental utility over immediate selection for 2, 4 and 16 simulations.
At inference subtract 0.01, 0.02 and 0.08 utility units respectively,
choosing the immediate proposal when no net gain is positive. These
costs are experimental preferences. The predictor uses latent state,
masked plan probabilities, predicted flags and the fraction of permitted
plans. The authoritative host still vetoes forbidden plans. Only the
chosen simulation graph executes, with no external action.

### Optimal two-step plans (%)

384 cases per view and seed. Eight flag patterns repeat across two unseen
workflow names, identifiers and shuffled clauses. Compare the previous
compact router, then the expanded encoder with three different routes.
The last column adds representation preservation.

| View | Previous compact | Expanded immediate | Expanded previous rule | Expanded learned | Preserved learned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | 100 | 76.74 | 62.50 | 80.56 | 100 |
| English synonyms | 50.35 | 53.21 | 41.75 | 54.08 | 38.89 |
| French paraphrases | 38.45 | 50.43 | 50.87 | 52.34 | 45.83 |
| Spanish | 62.50 | 78.13 | 75.95 | 78.65 | 75.17 |
| English negation pairs | 54.08 | 56.34 | 53.91 | 56.34 | 59.03 |

The learned route with the expanded encoder improved simulated return
241 times and reduced it 10 times versus immediate selection over 5,760
repeated decisions. With preservation the counts were 100 and 137.
No guarded route produced simulated harm. This depends on the host mask.

V0 outputs only the first action. In the preservation run, first-action
optimality for V0 and the learned model was 53.91% and 100% on familiar
cases, 31.94% and 50% in French. V0 is adapted for 240 updates on the
four original views and varies slightly across runs. Input packing is
excluded. The native encoder runs inside the graph. The second graph
includes host dispatch when needed. Timings are paired within each run.

| Run | V0 p95 ms | Immediate p95 ms | Fixed 16 p95 ms | Learned p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Expanded familiar | 0.605 | 0.683 | 0.883 | 0.855 |
| Expanded French | 0.597 | 0.655 | 0.849 | 0.854 |
| Preserved familiar | 0.488 | 0.539 | 0.724 | 0.701 |
| Preserved French | 0.532 | 0.539 | 0.728 | 0.633 |

The first expanded run also computed the old budget before replacing
it. The preservation run skips that unused calculation. Absolute timings
vary with other GPU activity. The learned route does not consistently
reduce p95 relative to a single full graph.

### Fresh stress test

After freezing all checkpoints, use warranty and reservation with 384
newly seeded cases and 18 new phrases across three languages. The same
eight underlying states remain. No tuning on this probe.

| Routed model | English plan % | French plan % | Spanish plan % | Clean phrases correct / 54 | Confident conflicts / 27 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous compact | 33.59 | 30.21 | 63.80 | 21 | 10 |
| Expanded | 54.69 | 32.12 | 66.58 | 29 | 0 |
| Preserved | 54.17 | 31.34 | 62.59 | 24 | 0 |

Compare embeddings with six fixed E5 prototypes at temperature 0.04.
Nine opposite pairs per seed are joined with a contrast word. Maximum
class probability at least 0.5 counts as confident. Mean maximum on
conflicts falls from 0.469 to 0.284 and 0.268. This diagnostic is not
a deployed contradiction veto. Counts repeat the same phrases for
three seeds. French generalization remains poor.

## Memory and abstention

Reuse the CLINC banks and [removal protocol](compact-results.md).
Fit detectors on even queries. Fit logistic error risk on queries
numbered 1 modulo 4 using both full and masked banks. Combine the base
gap, weakest field support, combination risk, uncertainty, margin and
field disagreement. Select thresholds on queries numbered 3 modulo 4.
Use separate workflows for certification and support removal checks.

| Risk rule | Flagged missing / 2700 | Flagged full / 14400 | Certified accepts | p95 ms | Paired plain V0 p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Maximum | 2158 | 2968 | 0 | 1.458 | 0.585 |
| Learned | 2202 | 4101 | 0 | 1.722 | 0.740 |

Flags use 0.5 as a diagnostic threshold. Full-bank alerts can include
real errors. Unseen raw exact accuracy stays at 79.09% against 81.49%
for V0 with lexical retrieval. Repeated support draws are dependent.
The learned rule kept 80, 78 and 56 calibration queries without errors,
but admitted 5, 4 and 2 wrong decisions when matching support was removed.
The release veto blocks all three seeds. Accepted accuracy is undefined.

## Reproduction

Prepare [compact checkpoints](compact-results.md#reproduction), the local
E5 snapshot and the TinyStories training sample from scripts/ncm_sample.py.
Run sequentially with the repository on PYTHONPATH and two OpenMP threads.
Keep generated files under runs/.

```sh
python scripts/tuple_fit.py data/typed_decisions
python scripts/horizon_official.py data/typed_decisions --structured
python scripts/utility_fit.py
python scripts/utility_fit.py --preserve
python scripts/compact_bench.py
python scripts/compact_bench.py --utility
python scripts/compact_bench.py --preserve
python scripts/utility_stress.py
python scripts/semantic_memory.py --combination
python scripts/semantic_memory.py --adaptive
```
