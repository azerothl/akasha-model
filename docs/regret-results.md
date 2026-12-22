# Candidate-conditioned decisions and selective simulation

Keep V0 as the default. The new conditional model gives the highest
observed official exact match rate. The gain over joint NCM is small
and uncertain, field accuracy drops, and no arm meets the risk rule.
The simulator uses separate checkpoints and supplies no evidence of
production safety.

## Official comparison

Use the [previous recipe](utility-results.md) with an RTX 4080 SUPER and
seeds 17, 29 and 41. Preserve 1,000 training, 100 validation, 100 risk
and 400 test cases. Interleave CUDA Graphs after 32 warmups, single
prepacked requests including copies and CPU readback. Exclude preparation
and capture. Check eager equivalence on all 400 cases. Report means of
per-seed metrics. Repeated seeds share the same dossiers.

| Model | Exact % | Field % | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.381 | 0.619 |
| Joint NCM | 15.75 | 60.47 | 0.592 | 0.824 |
| Transition | 15.42 | 60.32 | 0.630 | 0.859 |
| Official only | 14.08 | 60.00 | 0.618 | 0.898 |
| Shared | 13.25 | 59.98 | 0.623 | 0.897 |
| Contrastive | 13.50 | 59.82 | 0.616 | 0.880 |
| Split compact | 14.42 | 60.72 | 0.624 | 0.893 |
| Tuple energy | 14.42 | 59.55 | 0.624 | 0.908 |
| Calibrated energy | 14.42 | 59.55 | 0.669 | 0.945 |
| Conditional suffix | 16.75 | 59.65 | 0.638 | 0.909 |
| Validation-selected per schema | 15.17 | 59.48 | 0.636 | 0.939 |

There are no observed post-action states in these dossiers. Fit the
conditional distribution of each field given the preceding fields in
schema order and frozen NCM evidence. Use 160 updates per schema and
teacher prefixes only in training. Inference scores all candidate
prefixes in parallel with cached representations. Add the difference
between conditional and empty-prefix log scores to joint NCM. Choose
the multiplier from 0, 0.125, 0.25, 0.5 and 1 on validation log loss.

Exact matches rose from 66/63/60 to 69/70/62. Across seed repeats the
new head gained 48 matches and lost 36. A paired bootstrap with 10,000
draws, averaging seeds per dossier then resampling within workflow,
puts the 95% interval for the difference at −0.67 to +2.58 percentage
points. This excludes seed uncertainty and repeated experiment selection.
The invoice workflow lost 0.67 points. Adding archival metadata yielded
16.58% versus 15.08% for joint. On the existing 96 authored stress cases
with hypothetical labels, scores were 13.19% versus 10.42%.

The suffix p95 is 1.47 times V0, within the twofold ceiling. Brier
worsened from 0.1235 to 0.1294 versus joint. At confidence 0.5 the
suffix kept 4, 1 and 3 risk cases with 4, 0 and 1 errors. No predictor
including V0 passes the corrected one-sided 5% bound at any threshold
in 0, 0.1, 0.25, 0.5. Certified coverage is zero.

## Offline business trajectories

* Store the original split encoder outputs for 48 training phrases.
  Match entire padded trigram ID sequences. These are hashed features
  and can collide. Route other phrases through the enriched encoder.
  Known-only cases go directly to the plan head under the new router.
* Adapt the enriched branch with 600 supervised contrastive updates.
  Use 6,558 status strings, 588 ordered corrections and 333 contradictory
  statements including additional authored French phrases. Weight recent
  trigrams more heavily. Map the six status classes to frozen canonical
  vectors. The training data is synthetic and covers only three binary
  flags. Generalization to real business histories remains untested.
* Compare the two-step predicted states of each candidate plan. Fit
  a residual on discounted simulator return using the latent state and
  both predicted outcomes. Train for 180 updates on even training
  dossiers. Use odd dossiers for 400 updates of a separate budget
  predictor. Each half includes the same six language views and two
  corruption levels, with and without 35% trigram dropout.
* Estimate positive gain, downside and error probability for candidate
  budgets before dispatch. Subtract 1.5 times predicted downside and
  the [previous costs](utility-results.md) from gain. Choose immediate
  selection when no simulation has positive net value. Reject when the
  larger of conflict and predicted error exceeds 0.05, or a flag is
  unknown. This is an experimental operating point without certification.
  Host preconditions always mask forbidden plans. No real action runs.

### Ablations and generalization

Each row has 384 cases per seed, with eight flag patterns repeated across
permutations and identifiers. The first five views use shipment and
subscription. The next four use warranty and reservation. The French
update view uses two familiar clauses and an opposite verification
statement followed by a correction with “désormais”. Evaluate both
directions. The separate contradiction probe uses “et aussi” instead
and has no unambiguous target. Exclude it from accuracy.

| Optimal two-step plan % before abstention | Previous utility | Stable memory only | Contrastive | Corrected return | Immediate | Regret | Separate conflict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 80.56 | 100 | 100 | 100 | 100 | 100 | 100 |
| English synonyms | 54.08 | 54.08 | 33.07 | 33.07 | 32.38 | 32.12 | 32.29 |
| French paraphrases | 52.34 | 52.34 | 83.07 | 83.33 | 83.33 | 83.33 | 83.25 |
| Spanish | 78.65 | 78.65 | 82.20 | 82.20 | 83.25 | 87.41 | 87.50 |
| English negations | 56.34 | 56.34 | 58.33 | 58.33 | 58.33 | 58.33 | 58.33 |
| Additional English | 54.69 | 54.69 | 50 | 50 | 50.17 | 50.17 | 54.34 |
| Additional French | 32.12 | 32.12 | 33.33 | 33.33 | 34.29 | 33.42 | 33.42 |
| Additional Spanish | 66.58 | 66.58 | 67.97 | 67.97 | 68.06 | 63.80 | 62.41 |
| French update | 78.82 | 78.04 | 76.82 | 76.91 | 78.99 | 83.16 | 79.60 |
| Mean | 61.57 | 63.65 | 64.98 | 65.02 | 65.42 | 65.75 | 65.68 |

The memory, contrastive and return columns incrementally modify the
previous utility system, keeping its router. Immediate bypasses simulation
on the new representation. Regret changes that router. Relative to immediate,
regret improves simulated utility 245 times and reduces it 255 times.
Ties and utility magnitudes matter. The effect of return correction alone
is small. No guarded plan produced simulated harm. All comparisons rely
on authoritative simulator flags and the same veto.

V0 outputs the first action only, adapted on the original four training
views for 240 updates. In the main run it gets 53.82% optimal first actions
on familiar cases and 31.86% on French paraphrases versus 100% and 83.33%
for regret. On additional French, V0 leads 41.49% to 33.51%.

### Selective decisions

Of 10,368 repeated observations, regret accepts 1,937 (18.68%) with 97
errors (5.01%). Seed 29 accounts for 96 of those errors. It accepts
251 French paraphrases with 96 errors. The conflict head flags every
French correction as a contradiction at a diagnostic threshold of 0.5.

After observing that failure, fit a separate linear trigram detector on
the same examples and refit the budget and risk head with frozen outcome
weights. Treat this second run as exploratory. It flags 384/1,152
corrections and all 1,152 conflicts. Both variants still abstain on every
correction and conflict at the actual operating point. The separate
variant accepts 1,324 cases (12.77%) with no observed errors, including
1,098 familiar cases, 144 additional English and 82 additional Spanish.
No French cases pass. These repeated synthetic inputs cannot establish
a population error guarantee.

### Paired p95 in milliseconds

| Main run | V0 | Previous utility | Regret | Regret with abstention |
| --- | ---: | ---: | ---: | ---: |
| Familiar | 0.405 | 0.653 | 0.487 | 0.499 |
| French paraphrases | 0.459 | 0.653 | 0.776 | 0.593 |
| French update | 0.606 | 0.807 | 0.969 | 0.718 |

The same warmup and packing convention applies. Time the first graph,
host decision and requested follow-up graph, checking all outputs against
batched predictions. Early abstention avoids simulation. The selective
update timing measures only refusals. Familiar cases never invoke
lookahead.

## Reproduction

Prepare the [utility checkpoints](utility-results.md#reproduction),
including the earlier split and latent caches. Run sequentially with
CUDA PyTorch, two OpenMP threads and the repository on PYTHONPATH.
Generated weights and outputs stay under runs/.

```sh
python scripts/suffix_fit.py data/typed_decisions
python scripts/horizon_official.py data/typed_decisions --suffix
python scripts/suffix_audit.py data/typed_decisions
python scripts/regret_fit.py
python scripts/regret_bench.py
python scripts/regret_fit.py --separate
python scripts/regret_bench.py --separate
```
