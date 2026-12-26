# NCM alignment and early source selection

**Keep V0 as the default.** The strongest 344k and compact variants
solve 313 and 304 complete dossiers out of 1,200 repeated evaluations.
Their respective [joint parents](coadapt-results.md) solve 223 and 199.
The main gain comes from adding a learned readout of observable business
features. Both fit the latency budget. Neither meets the absolute Brier
limit or certifies any decisions on the official risk split.

Use the mixed compact for further latency experiments and the mixed 344k
for comparison on exact answers. The experimental code does not execute
tools or change the [default](../akasha_model/hybrid_bench.py).

## GPU comparison

Repeat 400 test cases on an RTX 4080 SUPER with seeds 17, 29 and 41.
Preserve 1,000 training, 100 calibration and 100 independent risk cases.
The [typed-decisions dataset card](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/blob/main/README.md)
describes synthetic cases with teacher labels. Exact measures agreement
on all five answers. Field measures individual agreement across the 6,000
repeated answers. Each case contributes three times to counts. Metadata
and Authored refer to the original 400 noisy dossiers and 96 separately
written stress cases per seed. All accuracy columns precede abstention.

| Model | Exact % | Field % | Joint Brier | Graph p95 ms | Live p50 ms | Live p95 ms | Repeat p95 ms | Metadata % | Authored % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.0390 | 0.751 | 0.492 | 0.723 | 0.769 | 4.33 | 0.00 |
| Conditional E5 | 19.67 | 64.72 | 0.1527 | 1.278 | 3.616 | 4.179 | 4.217 | 19.25 | 19.10 |
| 344k correction | 19.33 | 62.75 | 0.1515 | 1.867 | 1.129 | 1.398 | 1.407 | 18.50 | 11.46 |
| 344k joint | 18.58 | 62.43 | 0.1410 | 1.756 | 1.039 | 1.306 | 1.312 | 17.75 | 10.76 |
| Compact joint | 16.58 | 60.27 | 0.1245 | 0.579 | 0.446 | 0.703 | 0.720 | 16.67 | 9.03 |
| 344k continued | 18.67 | 62.53 | 0.1406 | 1.667 | 0.999 | 1.269 | 1.269 | 17.67 | 10.42 |
| 344k aligned | 18.75 | 62.50 | 0.1419 | 1.710 | 1.002 | 1.269 | 1.269 | 17.25 | 11.46 |
| Compact continued | 16.50 | 59.95 | 0.1237 | 0.573 | 0.429 | 0.708 | 0.730 | 16.58 | 9.38 |
| Compact aligned | 17.25 | 60.37 | 0.1283 | 0.570 | 0.417 | 0.696 | 0.701 | 17.17 | 10.07 |
| 344k facts | 25.42 | 70.62 | 0.1728 | 1.742 | 1.058 | 1.376 | 1.360 | 23.83 | 19.79 |
| 344k mixed | 26.08 | 71.13 | 0.1734 | 1.687 | 1.066 | 1.368 | 1.377 | 24.92 | 19.79 |
| Compact facts | 24.25 | 68.30 | 0.1643 | 0.662 | 0.494 | 0.779 | 0.811 | 23.92 | 14.24 |
| Compact mixed | 25.33 | 69.13 | 0.1681 | 0.604 | 0.468 | 0.750 | 0.799 | 25.33 | 15.62 |

Use 32 warmups, single requests, rotating arm order, CUDA Graphs and CPU
readback. Average per-seed percentiles. Graph timing uses prepared inputs.
Both live passes include native text features or E5 embedding, source
selection where enabled, any business features, calibration and output
masks. They start with base question tensors available. If early selection
changes a large-model record the prior is rebuilt. The separate raw timing
below includes base preparation from scratch. Graph and eager results agree.
The two frozen replays check cached predictions, calibration, masks and
stress counts. The p95 limits of twice V0 are 1.447 and 1.538 ms. Only
conditional E5 exceeds them.

Use 10,000 paired resamples within workflows, averaging the three seeds
for each dossier before sampling. Mixed 344k gains 21.83 percentage points
over V0 (95% interval +18.33 to +25.42) and 7.50 over its joint parent
(+5.42 to +9.58). Mixed compact gains 21.08 over V0 (+17.42 to +24.67)
and 8.75 over its parent (+6.67 to +10.92). These intervals are descriptive.
Repeated experiments on this test suite limit generalization claims.

## Architecture and training

- **Continued** starts from the original joint checkpoint. **Aligned**
  first maps the recipient encoder's normalized segment states into the
  other model's space. Fit a shared 384-dimensional ridge map on up to
  4,096 sampled training prefixes per process and the 1,000 training
  dossiers. Fold it and the donor's normalization into the donor's first
  affine projection. Import the later horizons and conditional transition.
  Only the recipient encoder runs at inference.
- Continue both versions of each model for 673 updates on the same
  343,940 windows of loans, fines and incidents. Preserve 48 typed rows
  and 48 relation examples per update, the temporal supervision, memory
  distillation and teacher mixture. The compact still uses 16 augmented
  views per typed batch. Twelve GPU fits use matched update and example
  counts. Alignment has additional setup cost.
- **Facts** augments the aligned model with a separate five-field
  logistic readout for customer service and invoice processing. Use
  only the visible context. Features include English phrase patterns,
  account history, order and invoice price or quantity differences,
  previous invoice IDs and deadlines. The 64-dimensional feature
  vector includes a bias and padding. Fit with a mixture of 60% hard
  labels and 40% supplied distributions on training data.
- **Mixed** uses the same architecture and includes 600 procedurally
  labeled training examples per targeted workflow, weighted 0.15 each.
  The simulated support policy uses topic, tone, escalation, order value
  and deadline. Invoice rules use duplicates, discrepancies, delivery
  and payment terms. The simulation and the readout share domain
  assumptions. These cases are separate from the public benchmark.
- For both augmented variants, precompute one linear projection covering
  all option tuples. Add 0.75 times its score to 0.65 times the aligned
  score before joint decoding. These fixed weights are experimental.
  Agent traces and security incidents keep the aligned logits unchanged.

### Where gains come from

Each cell gives exact decisions out of 300 and correct fields out of
1,500. Each workflow contains 100 distinct held-out dossiers.

| Model | Agent traces | Customer service | Invoices | Security incidents |
| --- | ---: | ---: | ---: | ---: |
| 344k correction | 85 / 1044 | 29 / 821 | 59 / 900 | 59 / 1000 |
| 344k joint | 81 / 1039 | 28 / 819 | 55 / 884 | 59 / 1004 |
| Compact joint | 76 / 976 | 12 / 762 | 52 / 890 | 59 / 988 |
| 344k continued | 81 / 1039 | 28 / 823 | 57 / 885 | 58 / 1005 |
| 344k aligned | 84 / 1043 | 28 / 822 | 56 / 880 | 57 / 1005 |
| Compact continued | 75 / 975 | 12 / 756 | 52 / 889 | 59 / 977 |
| Compact aligned | 76 / 983 | 14 / 760 | 55 / 894 | 62 / 985 |
| 344k facts | 84 / 1043 | 47 / 976 | 117 / 1213 | 57 / 1005 |
| 344k mixed | 84 / 1043 | 46 / 989 | 126 / 1231 | 57 / 1005 |
| Compact facts | 76 / 983 | 40 / 920 | 113 / 1210 | 62 / 985 |
| Compact mixed | 76 / 983 | 44 / 947 | 122 / 1233 | 62 / 985 |

Relative to equal-budget continuation, alignment alone changes 344k
accuracy by +0.08 points (−0.50 to +0.67) and compact accuracy by +0.75
(−0.08 to +1.67). Adding the readout trained on official data gains
6.67 points (+4.75 to +8.67) and 7.00 (+5.25 to +8.83). Adding simulated
training cases to that readout contributes another 0.67 (−0.17 to +1.50)
and 1.08 (+0.08 to +2.17). Most of the gains come from invoices.
Customer service remains difficult, with 46/300 and 44/300 exact.

### Does the predicted context help the decision?

Keep the mixed checkpoints frozen. Reproduce the full per-workflow exact
and field counts in batches. Replace the predicted future vector with
zeros, then rotate it by one case inside each workflow. In a separate
control, score only the trained business projection on the two workflows
it supports. No model is refitted. The rotation is diagnostic and never
runs in the live or risk protocol.

| Model | Intervention | Exact / 1,200 | Fields / 6,000 | Changed | Support and invoices / 600 | Fields / 3,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 344k mixed | full | 313 | 4268 | 0 | 172 | 2220 |
| 344k mixed | zero | 316 | 4265 | 51 | 172 | 2220 |
| 344k mixed | rotate | 316 | 4274 | 56 | 171 | 2221 |
| 344k mixed | only | n/a | n/a | n/a | 183 | 2253 |
| Compact mixed | full | 304 | 4148 | 0 | 166 | 2180 |
| Compact mixed | zero | 300 | 4114 | 212 | 173 | 2192 |
| Compact mixed | rotate | 297 | 4135 | 173 | 162 | 2170 |
| Compact mixed | only | n/a | n/a | n/a | 183 | 2253 |

The projection alone agrees on 61 of 200 distinct support and invoice
cases. It is seed-independent, so the 183/600 count repeats those 61
successes three times. The fixed blend reaches 172/600 on the 344k and
166/600 on the compact. Removing the future changes 212 compact outputs
and loses four exact answers overall, yet recovers seven on those two
workflows. On the 344k, zeroing and rotating the future each recover
three exact answers overall. The evidence supports testing selective
use of predicted context. The projection alone covers only two workflows
and has no standalone deployment qualification.

## Early source selection and raw latency

All new models apply the existing version ranker and a speaker classifier
trained on the 1,006 labeled messages in the official training subset.
The 344k builds the evidence prior and native features from the same
selected record. The original parents retain the public speaker model
and filter only the native segments. The assumed precedence of a primary
over a replica still comes from synthetic rules.

Start a separate GPU pass from parsed records with labels, targets and IDs
removed and no cached tensors. Rebuild the question inputs required by V0
and the 344k models. Compact graphs accept only native trigrams and, where
needed, business features. Time preparation through CPU output masks.
Exclude disk and JSON parsing. All clean predictions reproduce the main
pass. Compare p95 within this separate seven-arm run.

Authority inserts a newer stale replica against a primary revision.
Archive inserts an obsolete record using a held-out marker. Masked
repeats an agent reply after the final request and hides speaker roles.
Permuted swaps the two final entries while preserving timestamps.
The four change columns count answers differing from clean, out of 1,200.
The final two count exact answers on the entire modified set. The speaker
tests modify 87 of 400 dossiers per seed.

| Model | Clean p50 ms | Clean p95 ms | Authority p95 ms | Authority Δ | Archive Δ | Masked Δ | Permuted Δ | Masked exact | Permuted exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 2.259 | 3.094 | 3.513 | 151 | 2 | 12 | 12 | 51 | 51 |
| 344k joint | 3.002 | 3.949 | 4.535 | 584 | 323 | 112 | 115 | 217 | 218 |
| Compact joint | 0.446 | 0.656 | 0.798 | 0 | 0 | 45 | 45 | 199 | 199 |
| 344k facts | 3.041 | 4.010 | 4.450 | 0 | 0 | 102 | 92 | 303 | 304 |
| 344k mixed | 3.062 | 4.042 | 4.466 | 0 | 0 | 102 | 101 | 312 | 310 |
| Compact facts | 0.513 | 0.813 | 0.874 | 0 | 0 | 77 | 74 | 286 | 287 |
| Compact mixed | 0.471 | 0.769 | 0.824 | 0 | 0 | 77 | 77 | 302 | 299 |

The mixed compact needs roughly a quarter of V0's raw p95. This advantage
comes mainly from skipping base tensor preparation. Both mixed models
recover all clean outputs on the two explicit version tests. Masked
roles still cause 102 and 77 changes. The compact parent changes fewer
answers there. No certified response is emitted on any raw view.

## Risk and abstention

### Official benchmark

Retain the [correlated error model](coadapt-results.md#correlated-errors-and-abstention)
for the parents and new variants. Use the existing out-of-fold proxy for
each family and adjust offsets on 100 calibration cases. V0, E5 and the
corrected 344k keep their earlier policies. Keep the same four thresholds
per policy, the Bonferroni correction and the one-sided 5% binomial limit.
For partial output a dossier fails if any selected field is wrong.

The required absolute joint Brier is at most 0.0490. V0's low prevalence
of correct dossiers gives it a low absolute Brier even with a constant
forecast. To distinguish these effects, report the mean per-seed variance
of exact success as a retrospective constant baseline. Skill is one minus
the ratio of the measured joint Brier to that baseline. This descriptive
quantity uses test prevalence only for reporting. It does not change any
threshold or qualification decision. Field Brier uses individual marginals.
The four right columns show an uncertified 0.95 partial confidence cutoff.

| Model | Field Brier | Constant joint | Skill % | Fields | Wrong fields | Dossiers | With errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0.2293 | 0.0404 | 3.41 | 0 | 0 | 0 | 0 |
| Conditional E5 | 0.2090 | 0.1580 | 3.36 | 320 | 26 | 267 | 23 |
| 344k correction | 0.2128 | 0.1559 | 2.84 | 219 | 20 | 176 | 18 |
| 344k joint | 0.2173 | 0.1513 | 6.80 | 1 | 0 | 1 | 0 |
| Compact joint | 0.2216 | 0.1382 | 9.94 | 6 | 0 | 6 | 0 |
| 344k continued | 0.2169 | 0.1518 | 7.41 | 1 | 0 | 1 | 0 |
| 344k aligned | 0.2166 | 0.1523 | 6.83 | 1 | 0 | 1 | 0 |
| Compact continued | 0.2220 | 0.1376 | 10.12 | 6 | 0 | 6 | 0 |
| Compact aligned | 0.2215 | 0.1427 | 10.12 | 9 | 0 | 9 | 0 |
| 344k facts | 0.1877 | 0.1895 | 8.84 | 11 | 0 | 11 | 0 |
| 344k mixed | 0.1849 | 0.1928 | 10.08 | 7 | 0 | 7 | 0 |
| Compact facts | 0.1971 | 0.1836 | 10.50 | 23 | 0 | 23 | 0 |
| Compact mixed | 0.1940 | 0.1890 | 11.05 | 21 | 0 | 21 | 0 |

Both mixed models improve field Brier and joint skill, yet their absolute
joint Brier increases. The compact model estimates 93.9 multiple errors
on invoices where 59 occur. The 344k estimates 128.4 on security incidents
where 156 occur. All 13 models emit zero certified complete answers and
zero certified fields on the official benchmark. Accepted accuracy is
undefined. On the fixed partial grid, even zero errors require at least
86 selected risk dossiers. The most permissive threshold selects at most
70 for mixed 344k and 59 for mixed compact. At a diagnostic 0.90 cutoff,
mixed compact returns 269 fields with no observed errors across repeated
test evaluations. That result cannot set a threshold on the test set.

### Independent simulated histories

The official dataset provides no additional untouched five-field risk
partition. Generate separate support and invoice histories from fixed
rules, balanced across the two workflows. Keep training (1,200),
calibration (600), risk (1,200) and test (1,200) disjoint by context.
Use distinct prompt, tone, deadline and agent templates by split, plus
different invoice vendors. Fit a separate pattern model on 400 calibration
cases and adjust offsets on the remaining 200. Compare risk checks on
the first 100 and all 1,200, with identical frozen test outputs. Large
binomial coefficients are evaluated in log space to avoid overflow.

The table reports exact and field agreement before abstention, followed
by dossiers receiving any fields on the same 1,200-case test repeated
three times. The last columns refer to the larger risk set. An error
affects a dossier if at least one emitted answer is wrong.

| Model | Exact % | Field % | Dossiers at 100 | Dossiers at 1,200 | Bad dossiers | Fields emitted | Wrong fields |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 1.56 | 40.23 | 0 | 0 | 0 | 0 | 0 |
| 344k joint | 3.11 | 43.96 | 0 | 0 | 0 | 0 | 0 |
| Compact joint | 1.69 | 38.49 | 0 | 0 | 0 | 0 | 0 |
| 344k facts | 13.89 | 62.08 | 0 | 2199 | 98 | 3467 | 98 |
| 344k mixed | 30.53 | 77.36 | 1094 | 3428 | 118 | 7018 | 119 |
| Compact facts | 11.67 | 57.35 | 0 | 1538 | 5 | 1829 | 5 |
| Compact mixed | 28.14 | 76.77 | 0 | 3253 | 99 | 6449 | 101 |

No full tuple qualifies. At 1,200 risk cases, the mixed compact emits
partial answers on 3,253/3,600 repeated test cases with errors in 99
(3.04% of answered cases). Per-seed error rates are 2.79%, 4.24% and
1.95%. Mixed 344k reaches 3,428/3,600 with 118 errors (3.44%).
For seed 41, its selected threshold yields 68 errors in 1,133 cases
(6.00%) despite a 3.63% upper bound in the earlier cohort. The 344k
facts model also exceeds 5% on that seed (8.33%). These policies were
checked separately per seed. The test uses different templates and the
binomial guarantee does not protect against that shift. No simulated
evidence enters the official promotion decision.

### Independent source-role audit

Reapply the [structured history estimator](coadapt-results.md#ambiguous-sources-in-structured-histories)
on three real XES archives. Strip role suffixes and actor identifiers.
Learn from cases wholly within January 2017 through May 2018. Reserve
June through September 2018 for the independent risk check and October
through December 2018 for testing. Exclude cases crossing boundaries.
Group simultaneous activities before constructing history. A case is
eligible if it has an activity with multiple roles seen in training.
Use the minimum confidence over those activities, and count any incorrect
role as a failed case. Correct across three processes and four cutoffs.

| Process | Risk cases | Selected for bound | Errors | Upper % | Later cases | Selected | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Payments | 1,508 | 1,248 | 3 | 0.896 | 1,429 | 1,222 | 7 |
| Domestic trips | 2,239 | 1,887 | 0 | 0.290 | 2,095 | 1,835 | 0 |
| International trips | 628 | 0 | 0 | — | 428 | 0 | 0 |

The first two use a cutoff of 0.8. No cutoff qualifies on international
trips. The 4,375 eligible risk cases provide evidence only about role
identification. They do not adjudicate authority or license autonomous
five-field actions.

## Predicting future contexts

Forecast three pairs of future loan activities from the observed prefix.
Score 1,195, 1,078 and 917 pairs per seed across the three horizons. Score
complete paths among the 917 complete cases. Unknown pairs count as
misses. Beam uses eight paths and a training-only pair bank. The typed
decision path uses continuous states. Raw swap directly substitutes the
other joint model's forecaster. Folded adds the fitted map before joint
training. Facts and Mixed share the corresponding aligned predictor.

| Model | First pair % | Second pair % | Third pair % | Complete % |
| --- | ---: | ---: | ---: | ---: |
| 344k greedy | 75.06 | 62.55 | 34.53 | 29.37 |
| 344k joint | 73.42 | 62.34 | 27.19 | 23.95 |
| 344k joint beam | 73.44 | 61.01 | 34.17 | 28.17 |
| Compact joint | 76.15 | 62.80 | 34.68 | 28.72 |
| Compact joint beam | 76.21 | 62.80 | 34.68 | 28.90 |
| 344k continued | 75.06 | 62.80 | 34.68 | 29.33 |
| 344k continued beam | 75.01 | 62.77 | 34.68 | 29.33 |
| 344k aligned | 76.15 | 62.80 | 34.68 | 28.90 |
| 344k aligned beam | 76.21 | 62.80 | 34.68 | 28.90 |
| Compact continued | 76.15 | 62.80 | 34.68 | 28.72 |
| Compact continued beam | 76.21 | 62.80 | 34.68 | 28.90 |
| Compact aligned | 75.03 | 62.71 | 34.68 | 29.37 |
| Compact aligned beam | 74.95 | 62.65 | 34.71 | 29.33 |
| 344k raw swap | 15.03 | 5.60 | 3.49 | 0.00 |
| 344k raw swap beam | 19.69 | 7.70 | 6.43 | 2.00 |
| 344k folded | 76.12 | 62.80 | 34.68 | 28.72 |
| 344k folded beam | 76.07 | 62.80 | 34.68 | 28.90 |
| Compact raw swap | 76.12 | 60.48 | 32.46 | 23.74 |
| Compact raw swap beam | 76.12 | 62.74 | 34.68 | 28.90 |
| Compact folded | 73.44 | 62.18 | 29.33 | 24.90 |
| Compact folded beam | 73.31 | 60.92 | 34.35 | 28.10 |

On the large encoder the raw substitution yields zero complete paths
without search. Folding recovers 28.72% before any gradient steps.
Continued training alone reaches 29.33%, ahead of aligned 344k at 28.90%.
The aligned compact reaches 29.37%, matching greedy 344k on this cohort.

### Process transfer

Train a fresh readout for 320 steps per process on frozen features.
Predict a pair in the next 48 hours including empty slots. Keep the
earlier independent risk cohorts and four-process correction. Per seed
the chronological tests contain 1,403 loans, 1,215 international trips,
2,422 domestic trips and 1,692 payments.

| Model | Loans % | Trips % | Domestic % | Payments % | Loan coverage % | Errors / selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 72.32 | 50.78 | 56.73 | 56.19 | 49.94 | 9 / 2,102 |
| One-hot | 75.62 | 53.53 | 57.29 | 56.13 | 53.79 | 3 / 2,264 |
| E5 | 74.89 | 52.15 | 54.86 | 56.23 | 52.58 | 1 / 2,213 |
| 344k greedy | 75.41 | 52.84 | 55.42 | 55.93 | 53.60 | 0 / 2,256 |
| 344k joint | 75.34 | 52.70 | 55.16 | 55.87 | 53.12 | 0 / 2,236 |
| Compact joint | 75.50 | 53.14 | 55.33 | 55.89 | 53.74 | 0 / 2,262 |
| 344k continued | 75.22 | 52.87 | 55.15 | 56.15 | 53.53 | 0 / 2,253 |
| 344k aligned | 75.41 | 53.06 | 55.34 | 55.85 | 53.60 | 0 / 2,256 |
| Compact continued | 75.50 | 53.33 | 57.43 | 52.74 | 53.36 | 0 / 2,246 |
| Compact aligned | 75.43 | 53.11 | 54.93 | 55.87 | 53.55 | 0 / 2,254 |
| 344k raw swap | 75.17 | 53.17 | 55.09 | 55.97 | 53.46 | 0 / 2,250 |
| 344k folded | 75.31 | 52.76 | 55.11 | 55.93 | 53.72 | 0 / 2,261 |
| Compact raw swap | 75.46 | 53.00 | 55.59 | 55.97 | 53.74 | 0 / 2,262 |
| Compact folded | 75.43 | 52.98 | 57.42 | 54.75 | 53.48 | 0 / 2,251 |

Only the loan readout has certified coverage. Aligned 344k and compact
each accept 345 empty pairs across three seeds. Neither improves every
process. These certificates do not cover the typed benchmark.

### Memory and conflicting evidence

Measure optimal planning before abstention on nine views of 384 cases per
seed and 768 repeated reversed cases. Count retained conflicts out of
4,992 repeated contradictory or simultaneous cases. Shared uses the
earlier multilingual E5 resolver.

| Encoder | Native nine % | Reverse % | Conflicts kept | After veto | Shared nine % | Reverse % | Conflicts kept | After veto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 344k joint | 74.18 | 91.67 | 596 | 0 | 76.06 | 100.00 | 0 | 0 |
| Compact joint | 71.30 | 91.67 | 0 | 0 | 71.77 | 91.67 | 0 | 0 |
| 344k continued | 74.58 | 91.67 | 528 | 0 | 76.45 | 100.00 | 0 | 0 |
| 344k aligned | 74.70 | 91.67 | 546 | 0 | 76.58 | 100.00 | 0 | 0 |
| Compact continued | 70.93 | 91.67 | 32 | 0 | 71.54 | 91.67 | 0 | 0 |
| Compact aligned | 70.83 | 91.67 | 0 | 0 | 71.48 | 91.67 | 0 | 0 |

The native aligned 344k still retains 546 conflicts before the veto.
The aligned compact retains zero. The host rejects all conflicts and
all reversed cases. Keep this safeguard.

## Next experiments

1. Compare a workflow router against the standalone business readout.
   Fit only on out-of-fold predictions and estimate when the predicted
   future adds useful information.
2. Strengthen support history encoding. Resolve every speaker, test
   unseen languages and measure whether customer intent survives masking
   and reordering.
3. Learn which horizon to use on the compact model. Keep the aligned
   predictor as a control and compare free forecasts with adaptive feedback.
4. Collect independently labeled five-field histories across sources and
   periods. Validate risk by workflow, time and template family. Keep the
   current host veto and gate until a fresh evaluation passes.

## Reproduction

Prepare [the previous checkpoints, caches and frozen source selectors](coadapt-results.md#reproduction).
Put the repository on PYTHONPATH and set OMP_NUM_THREADS to 2.
Use one CUDA benchmark at a time. Keep all datasets, checkpoints, logs
and frozen policies outside Git. Run the initial qualification before
either replay, raw timing or risk evaluation.

```sh
mkdir -p runs/align
python scripts/align_fit.py data/typed_decisions
python scripts/align_official.py data/typed_decisions > runs/align/official.txt
python scripts/align_official.py data/typed_decisions --replay > runs/align/replay.txt
python scripts/align_official.py data/typed_decisions --replay > runs/align/repeat.txt
python scripts/align_official.py --report
python scripts/align_latency.py data/typed_decisions
python scripts/align_transfer.py data/typed_decisions
python scripts/align_transfer.py --native
python scripts/align_transfer.py --memory
python scripts/align_risk.py data/typed_decisions
python scripts/align_roles.py
python scripts/align_ablation.py data/typed_decisions
pytest -q tests/test_align.py tests/test_coadapt.py tests/test_flow.py
```
