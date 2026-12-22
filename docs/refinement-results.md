# Iterative field refinement and hybrid observed dynamics

Keep V0 as the default. Joint NCM is the strongest official raw predictor.
Iterative corrections hurt independent field predictions. The new hybrid
world model slightly improves height forecasts over the continuous direct
model. These are separate experiments with distinct weights.

## Official rerun

Use the [previous recipe](horizon-results.md) on the GeForce RTX 4080 SUPER
with PyTorch 2.11 + CUDA 12.8. The official training, validation, risk and
test splits remain 1,000 / 100 / 100 / 400. Reuse the frozen checkpoints.
Average over seeds 17, 29 and 41. Timings are mean per-seed percentiles
for single prepacked queries after 32 warmups including CPU readback.
CUDA graph choices and probabilities were compared to eager execution on
all official requests.

| Predictor | Raw exact % | Field % | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Current V0 | 4.25 | 47.73 | 0.385 | 0.607 |
| Joint NCM | 15.75 | 60.47 | 0.606 | 0.854 |
| Transitions | 15.42 | 60.32 | 0.651 | 0.906 |
| Conditional dispatch | 15.42 | 60.15 | 0.626 | 0.864 |

The schema router executes one branch per request. No threshold meets the
5% error target on the official risk split, so coverage is zero and accepted
accuracy undefined. The CLINC risk split below cannot certify these schemas.

## Recurrent and direct predictions

Use the same observed Tetris sequence splits, 2,688 training windows and
672 test windows as the [multi-horizon study](horizon-results.md). Each
arm sees identical batches for 800 AdamW updates of 128 examples per seed.
Compute per update differs. The hybrid recursively predicts a ten-column
height profile from each move and the preceding predicted state. A learned
gate per column interpolates between the recurrent and direct profiles using
both estimates and their absolute disagreement. It sees only actions up to
the requested horizon. The expert policy head also sees the following piece.

| Height MAE in cells | 1 | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Continuous direct | 0.3132 | 0.4338 | 0.5857 | 0.7363 |
| Continuous hybrid | 0.3029 | 0.4228 | 0.5714 | 0.7329 |
| Hybrid with residual codes | 0.3050 | 0.4281 | 0.5754 | 0.7459 |
| Continuous hybrid with shifted actions | 0.9561 | 1.4153 | 1.8457 | 2.2033 |

| Next expert column exact % | 1 | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Continuous direct | 36.06 | 36.56 | 34.77 | 32.64 |
| Continuous hybrid | 36.46 | 36.16 | 35.07 | 33.78 |
| Hybrid with residual codes | 35.91 | 36.41 | 34.77 | 33.98 |

The eight-step MAE improvement is under 0.5%. The earlier recurrent-only
model still had lower one-step error (0.280). These overlapping windows
measure forecasts conditioned on recorded actions, not autonomous play.

Two 128-entry codebooks quantize successive residual directions of the
action embedding. Project the residual onto each selected direction, penalize
nonuniform soft usage, then learn the blend with the original continuous code.
The first level used 84, 85 and 83 codes on test. The second used 101, 98
and 102. The earlier single-codebook model used 31–33. More active codes
did not produce the best height forecasts.

## Field refinement

Each field first retrieves 16 neighbours. Three tied iterations exchange
a 24-dimensional state with the other four fields. They use the lexical
marginals and retrieved probabilities. Correction magnitude is bounded by
one minus the initial maximum probability. A gate mixes the recomposed
product with lexical tuple votes. Training uses the original masked source
workflow replicas and 120 updates at 0.003. Additional training views with
matching tuples hidden carry weight 0.1. The damping and weight were changed
after observing overcorrection in initial runs. Results are exploratory.

The frozen model is evaluated at 0, 1 and 3 iterations on identical cases.
Each column below measures exact tuples before abstention. The first two
columns each repeat 480 queries across ten draws and three seeds. The third
uses the 90 novel queries with all demonstrations outside the source tuple
vocabulary removed. The full bank contains labelled target demonstrations.

| Predictor | Familiar % | Unseen % | Restricted novel % |
| --- | ---: | ---: | ---: |
| V0 | 26.60 | 8.06 | 6.67 |
| V0 plus lexical memory | 77.59 | 81.49 | 0 |
| Fast lexical votes | 77.48 | 81.46 | 0 |
| Independent fields, 0 updates | 80.99 | 78.57 | 8.22 |
| Independent fields, 1 update | 77.43 | 75.76 | 5.00 |
| Independent fields, 3 updates | 76.18 | 74.10 | 5.59 |
| Refined fields mixed with lexical votes | 80.48 | 81.45 | 0.22 |
| Conditional route | 78.14 | 81.29 | 0 |

Zero updates is an ablation of the new weights. It also falls short of
the earlier independent result of 11% on the restricted subset.

## Additional workflows and selective execution

The [mapping](../scripts/refine_domains.py) adds 32 disjoint CLINC intent
classes grouped into eight workflows. Targets are explicit proxies for
operation, write, timing, monetary and personal context. Some intents share
a tuple. The groups share a corpus, and do not represent eight independent
production deployments. Exclude overlapping utterances including source
training, auxiliary, support and historic test examples.

- Tune on phone, kitchen, tasks and cards (320 validation queries).
- Check the frozen policy on music, clock, banking and settings (320 other
  validation queries). Each phase uses 64 examples from its own training
  intents plus 64 source examples.
- Choose the most accepted cases with empirical error at most 5%, at least
  20 accepted and at most 25% slow calls on tuning data. Break ties by
  raw hits and cost. A fallback candidate is diagnostic if infeasible.
  Slow-call share is a compute proxy. Measure wall time separately.
- Evaluate one fixed confidence threshold per seed on calibration using a
  one-sided 95% exact binomial upper limit. The limit assumes IID cases
  for a frozen predictor. It does not cover selection across seeds, repeated
  exploration, grouped queries or shifts to a different memory bank.

| Seed | Invoke refinement below | Accept at | Calibration errors / accepted | Upper bound | Pass |
| --- | ---: | ---: | ---: | ---: | --- |
| 17 | 0.0 | 0.995 | 0 / 53 | 5.50% | No |
| 29 | 0.4 | 0.990 | 0 / 79 | 3.72% | Yes |
| 41 | 0.2 | 0.995 | 0 / 56 | 5.21% | No |

Only seed 29 passes. Its calibration acceptances by workflow were 11, 24,
28 and 16. Removing all new-workflow support yielded no acceptances in
calibration. On the historical unseen suite, seed 29 accepted 877/4,800
repeated trials (18.27%) with one mistake, but made **46 errors in 46
acceptances** on 900 restricted trials. That restriction retains some target
examples and can give a wrong tuple high confidence. Failed seeds abstain
on all cases. These counts cannot support a general risk guarantee.

On the first unseen draw the mean CUDA Graphs p95 was 0.707 ms for V0,
0.696 ms for conditional execution and 1.193 ms for always running
refinement. The fast path handled 96.22% across all unseen draws, which
explains the conditional timing. Its p95 varied from 0.475 to 1.003 ms.
Batch and replay routing decisions and acceptance matched. No tools were
executed by the models.

## Reproduction

Complete the [previous recipe](horizon-results.md#reproduction) first.
Use CUDA PyTorch, two OpenMP threads and the repository on PYTHONPATH.

```sh
python scripts/horizon_official.py data/typed_decisions
python scripts/horizon_world.py --hybrid
python scripts/refine_transfer.py
```

The world benchmark reports horizons 1, 2, 4 and 8. The transfer script
reports exact counts for V0, lexical control, fast votes, three-step fields,
learned mixture and routing. Separate round0 and round1 counts use the same
weights. Timing pairs are median and p95 for V0, routing and full refinement.
