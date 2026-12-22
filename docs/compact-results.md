# Native semantic transfer and adaptive planning

Keep V0 as the default. The original joint NCM leads on complete dossiers.
The split model has a small numerical advantage on individual fields.
No official route qualifies for automatic acceptance.

## Official comparison

RTX 4080 SUPER, CUDA Graphs, single prepacked request, 32 warmups,
rotating order with CPU readback. Exclude capture and input preparation.
Use the [previous protocol](semantic-results.md) with unchanged official
splits of 1,000 training, 100 validation, 100 risk and 400 test cases.
Check every test replay against eager output. Average metrics and
per-seed percentiles over 17, 29 and 41 on the same 400 cases.

| Model | Exact % | Field % | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.385 | 0.599 |
| Joint NCM | 15.75 | 60.47 | 0.594 | 0.956 |
| Transition | 15.42 | 60.32 | 0.634 | 1.031 |
| Official supervision only | 14.08 | 60.00 | 0.631 | 0.978 |
| Shared adapter | 13.25 | 59.98 | 0.633 | 0.999 |
| Multilingual contrastive adapter | 13.50 | 59.82 | 0.632 | 0.986 |
| Split adapter | 14.42 | 60.72 | 0.634 | 1.013 |
| Validation-selected route per schema | 14.83 | 59.80 | 0.642 | 1.004 |

Split scores 57, 58 and 58 exact against 66, 63 and 60 for joint.
Its mean p95 is 1.69 times V0, below the twofold ceiling. At confidence
0.5 the split model kept 6, 4 and 7 calibration rows with 2, 0 and 3
errors. Even 0/4 yields a corrected upper bound of 66.56%. No threshold
among 0, 0.1, 0.25 and 0.5 passes the one-sided 5% risk criterion for
any official model. Certified coverage is zero. This also applies to V0.
Keeping the existing default leaves host policy and abstention intact.

## What changed

* Initialize from the multilingual contrastive checkpoint. Freeze the shared
  10-dimensional state encoder, reset official output heads and learn
  separate native decision and residual dynamics projections. Add 10% of
  the decision correction to joint scores. Official inference uses NCM
  codes and joint decoding. The simulator has its own plan head over
  filtered NCM context and three clauses. It never uses official labels
  as actions.
* Transfer normalized E5 embeddings into a 215,520-parameter byte trigram
  encoder with 4,096 buckets, a 48-dimensional sum and a projection to
  384. Fit cosine similarity and six status prototypes for 240 updates on
  48 English and French phrases including opposite meanings and negations.
  Freeze this encoder. Run 240 additional paired updates with 48 official
  dossiers and 48 simulated examples per step, including paired views,
  future states, flag, action and two-action plan losses. The split model
  has extra training and supervision. This comparison cannot isolate
  gradient separation alone.
* Train a logistic memory check on paired support banks where removing
  all exact matches preserves every individual value. Compare the strongest
  joint match with the weakest marginal and near matches for both field
  and final proposals. Combine risks by maximum with the previous checks.
* Use the larger of plan uncertainty (one minus maximum probability) and
  flag uncertainty (one minus the smallest absolute binary probability
  margin). Fixed boundaries of 0.05, 0.2 and 0.5 choose 0, 2, 4 or 16
  simulations. A veto forces 16. Mask forbidden plans at both stages.
  Only selected branches execute. This heuristic does not certify risk.

## Offline trajectories

Train on 768 cases across four workflows and evaluate 384 cases across
two held-out workflows per view. Eight flag patterns repeat with shuffled
clauses and identifiers. The new English view includes “not yet verified”
and “no longer blocked”. Titles remain English. E5 sees test phrases only
for inference. V0 gets the four original training views for 240 updates.
V0 outputs the first action only. Other plan columns require optimal
two-step utility after authoritative simulator checks. No external
action is run. All guarded plans had zero simulated harm.

| View | V0 first % | Adaptive first % | E5 plan % | Native direct plan % | Native 16 plan % | Adaptive plan % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 53.56 | 100 | 96.01 | 100 | 100 | 100 |
| English synonyms | 33.25 | 50.69 | 52.95 | 50 | 47.66 | 50.35 |
| French paraphrases | 31.86 | 42.88 | 42.01 | 53.30 | 37.24 | 38.45 |
| Spanish | 47.66 | 62.59 | 81.42 | 62.50 | 62.50 | 62.50 |
| New English negation pairs | 47.31 | 58.07 | 55.90 | 57.99 | 50 | 54.08 |

| View | Immediate | 2 | 4 | 16 |
| --- | ---: | ---: | ---: | ---: |
| Familiar | 1149 | 3 | 0 | 0 |
| Synonyms | 102 | 147 | 344 | 559 |
| French | 93 | 158 | 240 | 661 |
| Spanish | 370 | 364 | 271 | 147 |
| Negation pairs | 235 | 492 | 197 | 228 |

The optimized case graphs compute filtered context directly, skipping
unused field scores for both planners. E5 uses cached embeddings. Native
timings include the student on packed trigrams. Replay checks compare
every timed decision and budget with batched predictions. Adaptive timing
includes the host readback and dispatch to a second graph when needed.

| p95 ms | V0 first | Cached E5 | Native direct | Native 16 | Adaptive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | 0.503 | 0.612 | 0.499 | 0.674 | 0.517 |
| French | 0.529 | 0.603 | 0.517 | 0.710 | 0.793 |

On French paraphrases simulation is slower and loses 14.84 percentage
points versus immediate proposals. Uncertainty alone poorly predicts
whether planning will help. These small synthetic views cannot validate
general multilingual understanding. V0 adaptation varies slightly on
retraining. The tables use the final isolated timing run.

## CLINC memory

Repeat the [field coverage experiment](semantic-results.md) with ten bank
draws per seed. The 90 missing combinations per draw all retain individual
field support. Counts reuse queries across banks and seeds.

| Check | Missing flagged / 2700 | Full bank flagged / 14400 | Certified full (errors) | Certified missing (errors) |
| --- | ---: | ---: | ---: | ---: |
| Previous | 2129 | 2825 | 1551 (55) | 1 (1) |
| With combination check | 2158 | 2968 | 0 (0) | 0 (0) |

Detection improves from 78.85% to 79.93% at a 0.5 diagnostic threshold,
while full-bank alerts rise from 19.62% to 20.61%. Seeds 17 and 41
accepted 55 and 43 calibration queries without errors, with upper bounds
5.30% and 6.73%. Seed 29 passed on 91 full-bank queries but accepted
two incorrect answers after removing support. All three releases are
blocked. Raw unseen accuracy remains 79.09% against 81.49% for V0 with
lexical retrieval. Mean first-draw p95 with the combination check is
1.580 ms versus 0.606 ms for plain V0 in the same run.

## Reproduction

Prepare the [semantic checkpoints](semantic-results.md#reproduction).
Run sequentially on CUDA with two OpenMP threads and the repository
on PYTHONPATH. Generated files stay under runs/. The business script
reports timings in the column order of the p95 table.

```sh
python scripts/semantic_fit.py data/typed_decisions --compact
python scripts/horizon_official.py data/typed_decisions --compact
python scripts/compact_bench.py
python scripts/semantic_memory.py
python scripts/semantic_memory.py --combination
```
