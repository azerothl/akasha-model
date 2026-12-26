# Shared decisions, semantic trajectories and field coverage

Keep V0 as the default. The original joint NCM remains the best official
raw predictor. The simulator benefits from explicit checks. Neither the
language generalization nor the incomplete-memory test supports deployment.

## Official GPU qualification

RTX 4080 SUPER, PyTorch 2.11 + CUDA 12.8, seeds 17, 29 and 41. Preserve
1,000 training, 100 validation, 100 risk and 400 test cases. Interleave
single-request CUDA Graphs, verify against eager execution, rotate after
32 warmups, include readback and exclude input packing and capture. Report
mean per-seed percentiles. These graphs use native NCM features, without
the simulator's E5 encoder or lookahead.

| Predictor | Exact % | Field % | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Current V0 | 4.25 | 47.73 | 0.366 | 0.661 |
| Original joint NCM | 15.75 | 60.47 | 0.568 | 0.863 |
| Previous transition model | 15.42 | 60.32 | 0.614 | 0.958 |
| Adapter with official supervision only | 14.08 | 60.00 | 0.606 | 0.904 |
| Jointly trained adapter | 13.25 | 59.98 | 0.608 | 0.924 |
| Jointly trained adapter with contrast | 13.50 | 59.82 | 0.601 | 0.904 |
| Validation-selected schema route | 14.67 | 59.82 | 0.614 | 0.932 |

No candidate passed the [official risk rule](horizon-results.md). Coverage
after abstention is zero. The contrastive arm scored 50, 60 and 52 exact
versus 66, 63 and 60 for the original joint checkpoint.

## What was trained

Recreate the [transferred case weights](planning-results.md) from the
continuous Tetris checkpoint. Keep the NCM backbone frozen. Its contextual
vector enters a shared trainable 10-dimensional state encoder. Official
schemas contribute projected NCM codes and receive residual field logits
on top of the original joint prior. The simulator contributes projected
multilingual phrase vectors and uses this same state for action selection,
three flags and two-step consequence prediction. Only the simulator learns
from observed transitions. Official records contain no such labels.

Use 240 AdamW updates of 48 official examples, rotating schemas. Joint arms
also draw 48 simulated examples and random action pairs per update. The
contrastive loss pulls together shuffled paraphrases with the same three
initial flags and separates different states. Compare to the same adapter
without this loss. The shared encoder and simulator dynamics are trainable.
The multilingual E5-small encoder is frozen and input vectors are cached.

## Language and preconditions

Use 768 training cases and 384 test cases per formulation across the
previous held-out shipment and subscription templates. Train on two English
and two French renderings of the flags. Test on familiar English, the
previous English synonyms, new French phrases and Spanish phrases. The
case titles remain English. E5 encodes each of three delimited clauses
separately. These are controlled substitutions with eight possible states.
They do not measure free-form conversation. Adapt V0 on the same four
training views for 240 updates. It predicts one decision, not a plan.

| Formulation | V0 first % | Joint first % | Contrast first % | Joint plan % | Contrast plan % | Contrast plan after host % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar English | 54.51 | 99.57 | 100.00 | 90.71 | 96.01 | 96.01 |
| English synonyms | 33.16 | 57.99 | 62.93 | 46.79 | 52.95 | 52.95 |
| New French | 32.03 | 52.69 | 46.96 | 52.08 | 41.93 | 42.01 |
| Spanish | 46.88 | 77.00 | 90.02 | 64.41 | 81.42 | 81.42 |

First means that some optimal continuation exists. Plan requires both
actions to be optimal together. The original transferred model rerun scored
96.53% on familiar plans and 31.94% with synonyms. The difference to the
new model includes data augmentation and a different text encoder.

The host obtains the simulator's initial record through a separate channel.
It checks each of 16 two-action sequences, updates the projected flags
after verification or a request, stops on terminal states and selects the
highest-scoring admissible plan. A commit needs known state, verification,
approval and no block. No real permission is inferred and no tool executes.
The simulator grants a request if unblocked. Real external systems would
need independent observations before a later commit.

The contrastive planner proposed 0, 16, 132 and 0 invalid plans respectively
out of 1,152 repeated trials per formulation. The host left zero violations.
Exhaustive tests compare all 128 state/plan pairs to simulator outcomes.
The host can prevent invalid commits while still selecting suboptimal plans.

### Simulator latency

On 384 familiar English cases per seed, interleave eager runs after 32
warmups and compare two separate fixed-shape CUDA Graphs. Inputs and
token IDs are prepacked. The planner evaluates all 16 scenarios and checks
the host record. V0 returns only a first decision. All measured cache and
replay choices matched eager execution. The graph path uses resident
horizon indices to avoid a CPU index copy inside capture.

| Path | Median ms | p95 ms |
| --- | ---: | ---: |
| V0 eager | 0.994 | 1.942 |
| Contrastive planner eager, cached phrases | 5.927 | 11.834 |
| Contrastive planner eager, recompute E5 | 12.050 | 21.914 |
| V0 graph | 0.362 | 0.638 |
| Contrastive planner graph, cached phrases | 0.835 | 1.428 |

The graph planner costs 2.24 times V0 p95 even with cached phrases.
E5 cache misses are expensive. An earlier eager-only run measured 20.66 ms
p95 with E5 recomputed. Neither measurement includes tokenization.

## Field-level support

Add five logistic detectors to the [existing missing-tuple detector](planning-results.md).
For each proposed field value compare its strongest neighbours with those
supporting competing values, retrieval agreement and field confidence.
Train on full versus masked views, hiding all matching values for one field
at a time. Combine their risks with the tuple risk by maximum, for rejection
only. All five fields are required for an exact decision.

Use the original four tuning workflows with alternate queries reserved for
threshold choice. The tuning bank alone left too few negative monetary
examples. Discard that run. Add a source-only bank of 128 and 160 disjoint
training queries with monetary and nonmonetary examples. Require finite
fits. Use the same four separate calibration workflows as before.

| Missing field on calibration | Detected / 960 | False positives / 960 |
| --- | ---: | ---: |
| Operation | 829 | 119 |
| Write | 960 | 0 |
| Scheduled | 960 | 1 |
| Monetary | 960 | 101 |
| Personal | 927 | 6 |

Each row repeats 320 cases over three seeds. Removing every example of a
binary value leaves a particularly easy single-value bank. Removing a whole
tuple while keeping alternative combinations is harder. On the historic
restricted subset, detection at 0.5 was 78.85% versus 78.59% previously.
The full-bank false alarm rate on unseen requests rose from 16.74% to 19.62%.

| Seed | Full calibration errors / kept | Upper error % | Removed errors / kept | Release veto |
| --- | ---: | ---: | ---: | --- |
| 17 | 1 / 99 | 4.70 | 1 / 1 | Yes |
| 29 | 0 / 66 | 4.44 | 0 / 0 | No |
| 41 | 0 / 60 | 4.87 | 0 / 0 | No |

Across all seeds and ten banks, the post-veto route retained 1,551 of
14,400 unseen trials with 55 mistakes (10.77% coverage, 3.55% error).
It retained 281 familiar trials with two mistakes. It accepted one of
2,700 restricted trials and that decision was wrong. These are repeated
queries. A one-sided binomial bound per seed on the complete calibration
bank does not guarantee risk after a distribution shift.

Raw unseen accuracy stayed at 79.09% against 81.49% for V0 plus lexical
memory. The first draw's mean p95 was 1.612 ms versus 0.684 ms for V0,
above twice V0 latency. GPU timing includes the field checks and readback.


## Reproduction

Run the [planning recipe](planning-results.md#reproduction) first, including
plan_cases.py to save the transferred case weights. Use CUDA PyTorch, two
OpenMP threads and the repository on PYTHONPATH. The semantic scripts use
Transformers and the local multilingual-e5-small snapshot prepared by
scripts/latent_semantic.py via the previous E5 comparison. Generated assets
remain under runs/. Replace the data argument with the unchanged split
directory.

```sh
python scripts/semantic_data.py
python scripts/semantic_fit.py data/typed_decisions
python scripts/horizon_official.py data/typed_decisions --semantic
python scripts/semantic_memory.py
python scripts/semantic_latency.py
```

The latency script lists graph timings for V0 and cached planning, then
eager timings for V0, cached planning and planning including E5. Each pair
is median and p95. Memory diagnostics report sample count, false alarms
and detections by field. The plan_memory output conventions still apply.
