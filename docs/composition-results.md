# Field memory, selective routing and observed transitions

Keep V0 as the default. The router slightly improves raw official accuracy
but cannot accept a single official decision under the experimental risk rule.
On unfamiliar workflows retrieval remains heavily dependent on seeing the
desired combination among demonstrations.

## Official comparison

GeForce RTX 4080 SUPER, CUDA Graphs, three single-model runs with seeds
17, 29 and 41. Reuse the [joint and transition checkpoints](transition-results.md)
and unchanged 1,000 training, 100 validation, 100 risk and 400 test cases.
No tool execution. Exact requires all five correct answers.

| Arm | Exact % before rejection | Field % | Mean p95 ms |
| --- | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.547 |
| Joint NCM | 15.75 | 60.47 | 0.773 |
| Latent transitions | 15.42 | 60.32 | 0.827 |
| Transitions without pair bias | 12.42 | 59.95 | — |
| Learned router | 16.17 | 61.27 | 1.214 |

Removing the pair bias preserves the context-dependent residuals. The
router scored 59, 69 and 66 exact against 66, 63 and 60 for joint.
Five extra hits in 1,200 repeated evaluations are inconclusive. The graph
evaluates all four arms and returns their choices and the selected answer.
It exceeds twice V0 p95. Baseline latencies are from a separate interleaved
run. Timings use prepacked requests, 32 warmups, CPU readback and eager
parity checks on sampled queries. They exclude capture and input preparation.

Fit one logistic error predictor per arm using the top two probabilities,
entropy and agreement. Choose the minimum predicted risk. On disjoint
calibration data choose the largest accepted prefix with at most 5% observed
errors and at least 20 evaluations, keeping ties together. These are exploratory
settings, not a statistical guarantee. No official seed finds a feasible
threshold. Coverage is zero and accepted accuracy is undefined.

## CLINC and compositional generalization

Use the [previous CLINC splits](episode-results.md) with intent-derived
labels, 480 known and 480 unseen queries. Ten shuffled banks of 128 examples
each cover eight workflows. No workflow identifier reaches the graph.
Repeat the same queries for each draw and seed. Each field learns its own
ranking of lexical, native and three latent concept similarities and votes
over 16 neighbours. Independent decoding multiplies field marginals with
no pair prior. The learned memory and lexical control both see target labels
through the support bank.

Fit memory weights on the first alternating third of each source validation
workflow using domain-masked NCM replicas. Use the second third to learn
routing and the last third to calibrate acceptance, including both masked
and full views of those same source queries. V0 keeps its source training.
The validation bank has 64 source examples. Target queries are never used
to fit weights. Calibration views are correlated and the deployment bank
differs in size and composition.

| Predictor | Known exact % | Unseen exact % | Novel tuples % | Novel with restricted bank % |
| --- | ---: | ---: | ---: | ---: |
| V0 | 26.60 | 8.06 | 6.67 | 6.67 |
| Joint plus factors | 92.92 | 8.75 | 0 | 0 |
| Transitions | 92.92 | 9.17 | 0.74 | 0.74 |
| Independent factor marginals | 92.50 | 8.61 | 0 | 0 |
| V0 plus lexical retrieval | 77.59 | 81.49 | 88.11 | 0 |
| Learned field memory | 73.38 | 75.60 | 81.59 | 5.59 |
| Router before abstention | 85.26 | 79.19 | 86.07 | 0.52 |

Novel means 90 queries with a tuple absent from source training. The
restricted bank excludes every example whose tuple is absent from that
training set, without consulting the test answer. Other target-domain
examples can remain. This diagnostic separates copying an available tuple
from composing one. The field memory can compose some new answers but
does not beat raw V0 on this subset.

| Routed predictions | Accepted / 14,400 trials | Coverage | Error among accepted |
| --- | ---: | ---: | ---: |
| Known | 11,748 | 81.58% | 4.37% |
| Unseen | 9,736 | 67.61% | 9.34% |

Unseen error ranges from 5.52% to 12.76% across seeds. The router chose
lexical retrieval on 61.06% of unseen queries and field memory on 35.28%.
The interleaved first-draw benchmark measured p95 of 0.708 ms for V0 and
1.696 ms for the full graph. A second run including the restricted diagnostic
outside the timer measured 0.796 and 1.769 ms. Both miss the twofold budget.
All timed routed choices were checked against batch predictions.

## Observed trajectories

A separate experiment trains the same gated transition architecture from
scratch on the repository's Tetris engine. The expert selects the best
heuristic legal lock. Predict the next ten column heights from the current
profile, piece, column and rotation. Feed the predicted profile and second
recorded action back to predict the profile two moves ahead. Use that result
and the third piece to predict the expert's next column. Train 800 updates
on 3,456 overlapping windows from 128 sequences and evaluate 864 windows
from 32 separate sequences. Results average three seeds.

| Input | Height MAE after one move | After two | Next column exact % |
| --- | ---: | ---: | ---: |
| Recorded actions | 0.283 | 0.422 | 32.33 |
| Actions shifted one sample | 0.991 | 1.085 | 25.23 |
| Copy initial profile | 0.619 | 1.005 | 20.06 |

The controls reuse the policy head. Height alone cannot represent buried
holes. This measures conditional forecasts in a simulator, not autonomous
gameplay or transfer to observed business outcomes. No text weights were
updated from game data.

## Related arXiv work

- [Te-LAWM, December 2026](https://arxiv.org/abs/2612.20272) learns dynamics
  over temporally extended actions. A direct two-step predictor would isolate
  error accumulation in our recurrent experiment.
- [SkillWeaver, June 2026](https://arxiv.org/abs/2606.18051) separates task
  decomposition, retrieval and composition. Evaluate whether the right
  primitives are retrieved before tuning the final tuple decoder.
- [SCoRE, March 2026](https://arxiv.org/abs/2603.24704) addresses selective
  risk control. Its assumptions and calibration unit would need review
  before using repeated, shifted workflow data. Our cutoff is empirical.
- [ConceptLM, February 2026](https://arxiv.org/abs/2602.08984) predicts
  discrete multi-token concepts using vector quantization. Compare learned
  state codes against the hand-defined factors on held-out trajectories.

These papers motivate experiments. The table values are local measurements
and none of the papers' full methods was reproduced.

## Reproduction

Complete the [transition recipe](transition-results.md#reproduction) first
with CUDA PyTorch, two OpenMP threads and the repository on PYTHONPATH.

```sh
python scripts/transition_official.py data/typed_decisions
python scripts/compose_official.py data/typed_decisions
python scripts/compose_transfer.py
python scripts/compose_trajectory.py
```

Official counts and CLINC counts follow their respective table orders.
The CLINC timing array lists V0 then the full router, each as median and p95.
Trajectory outputs give one-step MAE, two-step MAE and column hit fraction.
