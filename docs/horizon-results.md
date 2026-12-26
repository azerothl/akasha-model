# Direct forecasts, concept codes and conditional execution

Keep V0 as the default. The joint checkpoint wins on raw official accuracy.
The conditional graph meets the official latency target but no tested
threshold establishes the requested experimental error target. The most
promising result is the continuous forecast at eight observed actions.

## Official typed decisions

Rerun on a GeForce RTX 4080 SUPER with PyTorch 2.11 + CUDA 12.8. Use the
[previous checkpoints](composition-results.md) and original 1,000 training,
100 validation, 100 risk and 400 test cases. Average single-model metrics
over seeds 17, 29 and 41. No model executes a tool.

| Predictor | Raw exact % | Field % | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Current V0 | 4.25 | 47.73 | 0.380 | 0.600 |
| Joint NCM | 15.75 | 60.47 | 0.594 | 0.973 |
| Latent transition | 15.42 | 60.32 | 0.635 | 1.044 |
| Conditional dispatch | 15.42 | 60.15 | 0.616 | 0.997 |

For each schema choose the arm with fewest validation tuple errors, breaking
ties by field errors then fixed arm order. Only that graph runs at inference.
The official graph returns a tuple and its probability. Conditional timing
includes the host decision. All times include prepacked buffer copies and
CPU readback, exclude packing and graph capture, and rotate order after
32 warmups. Each percentile is averaged over seeds. Initial timings were
discarded after a parameter lifetime issue. Replay now holds its callable.
All 400 test queries for all three arms and seeds matched eager execution
after all graphs were captured.

### Selective risk

For a frozen rule compute a one-sided exact binomial upper limit on error
among accepted calibration cases at four fixed thresholds. Use a Bonferroni
tail probability of 0.05/4 per threshold and maximize coverage subject to
an upper bound of 5%. Reject all if no threshold qualifies. Official thresholds
are 0, 0.1, 0.25 and 0.5. The lowest upper bound is 79.04% across official
runs. For CLINC the grid is 0.5, 0.75, 0.9 and 0.98. Even the best exploratory
balanced run reaches only 7.71%. **Both suites have zero certified coverage**
and undefined accuracy after abstention. Report raw predictions separately.

The nominal confidence calculation assumes independent identically distributed
calibration cases for a fixed predictor. It covers the four thresholds within
a run. It cannot certify domain shift, correlated queries, repeated model
selection or workflow-specific guarantees. Do not pool seeds or support
draws to increase calibration size. This is a binomial check, not SCoRE.

## Direct multi-horizon dynamics

Generate engine trajectories as in the [previous experiment](composition-results.md).
Take windows with eight recorded actions and a following piece. Use 2,688
overlapping training windows from 128 sequences and 672 test windows from
32 other sequences. Retrain all arms from scratch on identical batches
(800 AdamW updates of 128 at 0.005). Update counts match, compute differs.
The old recurrent model still trains on the first two steps and rolls
predicted heights forward. Direct models accumulate gated action features
from the initial board and forecast four profiles in parallel. Each forecast
sees only the actions up to its horizon. The corresponding policy head sees
the forecast and the following piece.

| Mean absolute height error in cells | 1 move | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Recurrent baseline | 0.280 | 0.418 | 0.584 | 0.759 |
| Continuous direct | 0.313 | 0.434 | 0.586 | 0.736 |
| Quantized direct | 0.378 | 0.519 | 0.687 | 0.898 |
| Continuous with shifted actions | 0.960 | 1.428 | 1.876 | 2.258 |

| Next expert column exact % | 1 move | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Recurrent baseline | 34.03 | 34.77 | 33.58 | 32.59 |
| Continuous direct | 36.06 | 36.56 | 34.77 | 32.64 |
| Quantized direct | 33.38 | 33.23 | 31.05 | 29.37 |

The discrete vocabulary maps piece, column and rotation to one of 128
learned unit vectors by cosine similarity, with straight-through gradients
and commitment loss. Only 31, 33 and 31 distinct codes appeared on test.
These are action concepts. No text weights were trained on game states.
This is conditional prediction given recorded expert moves, not autonomous
play. Direct training changes supervision as well as architecture. The small
eight-move gain is exploratory and does not imply better text decisions.

## Decomposition and recomposition

Use the [previous CLINC partitions and banks](composition-results.md).
Fit five similarity projections using masked source workflows. Each field
votes over its top 16 examples. A learned gate mixes their product with
lexical tuple votes using field confidence and retrieval scores. A cheap
lexical graph runs first. Invoke the NCM graph only below a confidence
threshold selected from 0.3, 0.5, 0.7, 0.9 and 1.1. Use alternating halves
of 320 familiar validation queries for fitting and calibration respectively.
The source bank has 64 examples. The mixed test bank has 128. No target
workflow identifier is supplied. The balanced follow-up additionally masks
all exact tuple matches in a second view of training queries and lowers
the learning rate from 0.07 to 0.025. It was added after the initial results,
so this comparison is exploratory.

| Raw exact % | Familiar | Unseen | Restricted novel tuples |
| --- | ---: | ---: | ---: |
| V0 alone | 26.60 | 8.06 | 6.67 |
| V0 plus lexical memory | 77.59 | 81.49 | 0 |
| Fast lexical votes | 77.48 | 81.46 | 0 |
| Independent fields | 78.19 | 78.01 | 11.00 |
| Learned mixture | 77.48 | 81.46 | 0.04 |
| Conditional mixture | 77.48 | 81.46 | 0.04 |
| Balanced independent fields | 79.84 | 72.63 | 6.81 |
| Balanced learned mixture | 81.74 | 78.38 | 4.37 |
| Balanced conditional mixture | 80.78 | 79.97 | 3.74 |

Each suite has 480 queries repeated over ten draws and three seeds. Restricted
evaluation removes every demonstration outside the source tuple vocabulary
and measures the 90 unseen queries with novel tuples. Before balancing, a
correct value occurs in the top 16 for 96.02% of restricted fields and all
five are available for 82.44% of queries. Only 57.04% of top-ranked field
values are correct. Independent voting recovers more novel combinations
than the learned gate. Balancing reduces all-five availability to 70.89%.

On unseen workflows, the cheap path handled 91.43% of requests initially
and 69.12% after balancing. On the first draw the interleaved mean p95
was 1.321 ms versus 1.125 ms for V0, then 1.962 versus 1.010 ms in the
balanced run. Two of three balanced seeds exceeded twice their own V0
p95. Treat timing as variable. Graph replay choices and acceptance matched
batch evaluation. The full bank is encoded before timing.

## Reproduction

Run the [previous recipe](composition-results.md#reproduction) first with
CUDA PyTorch, two OpenMP threads and the repository on PYTHONPATH.

```sh
python scripts/horizon_official.py data/typed_decisions
python scripts/horizon_world.py
python scripts/horizon_transfer.py
python scripts/horizon_transfer.py --balanced
```

Transfer exact counts are ordered as V0, lexical control, fast votes,
independent fields, learned mixture and conditional mixture. Timing rows
give median and p95 for V0 then conditional. World outputs list horizons
1, 2, 4 and 8. A shift of 97 rotates the action sequences across windows.
