# Selective rollback, missing support and counterfactual planning

Keep V0 as the default. The official joint checkpoint still gives the best
raw exact score. The new planner benefits from transferred dynamics on a
small synthetic task, but fails under vocabulary shift. The support detector
misses some high-confidence mistakes.

## Official GPU rerun

RTX 4080 SUPER, CUDA PyTorch, seeds 17, 29 and 41. The
[official procedure](horizon-results.md) reuses the frozen checkpoints,
the unchanged 1,000 / 100 / 100 / 400 splits, interleaved single-query
CUDA Graphs, 32 warmups, prepacked inputs, CPU readback and eager parity
checks. Average the per-seed percentiles. No CLINC or simulator updates
were applied to these models.

| Arm | Raw exact % | Field % | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.385 | 0.592 |
| Joint NCM | 15.75 | 60.47 | 0.594 | 0.828 |
| Latent transitions | 15.42 | 60.32 | 0.631 | 0.892 |
| Conditional dispatch | 15.42 | 60.15 | 0.607 | 0.879 |

No official threshold qualifies at the 5% error target. Accepted accuracy
is undefined at zero coverage. The remaining experiments test different
schemas and cannot replace this release check.

## Selective refinement and missing memory

Reuse the [same CLINC splits and support banks](refinement-results.md).
On each field keep the initial winner if its mass is at least 0.80.
Otherwise retain a changed winner only if it receives more support than
the original from the average of the initial and lexical field distributions.
This is a fixed proxy for error risk. The three latent iterations still
run for the whole batch. Selection concerns the resulting edits.

Fit a logistic detector on alternating queries of the four tuning workflows,
pairing each with a view that hides all exact support matches. It uses
nearest similarities, lexical masses and agreement across fields. Only
the training and stress harness uses the true tuple to remove demonstrations.
For inference the detector sees retrieval evidence only. If the estimated
missing probability is below 0.5 and lexical mass is at least 0.5, prefer
lexical votes. Otherwise use the rolled-back field product.

| Raw exact % | Familiar | Unseen | Restricted novel |
| --- | ---: | ---: | ---: |
| V0 | 26.60 | 8.06 | 6.67 |
| V0 with lexical retrieval | 77.59 | 81.49 | 0 |
| Initial fields | 80.99 | 78.57 | 8.22 |
| All refined fields | 76.18 | 74.10 | 5.59 |
| Selective rollback | 79.53 | 78.71 | 8.37 |
| Detector and lexical fallback | 79.02 | 79.09 | 8.37 |

On unseen requests rollback retained 472 of 3,504 proposed low-confidence
field changes. Each full suite uses 480 queries repeated across ten banks
and three seeds. Restricted evaluation uses the same 90 novel queries,
removing all tuples outside the source vocabulary. The detector flags
2,122/2,700 missing trials (78.59%) and 2,410/14,400 unseen full-bank
trials (16.74%). The 0.15 point improvement over initial fields on the
restricted set amounts to four repeated hits. It is inconclusive.

### Abstention

Tune the maximum missing probability and minimum confidence on the other
half of tuning queries. Require zero false accepts in the removal exercise
and at most 5% empirical error with the full bank. Check on the four
separate calibration workflows (320 queries), using one frozen threshold
pair per seed and the previous one-sided binomial bound for full support.

| Seed | Max missing | Min confidence | Full errors / accepted | Upper bound | Removed errors / accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 0.10 | 0.75 | 1 / 122 | 3.83% | 8 / 8 |
| 29 | 0.05 | 0.75 | 0 / 97 | 3.04% | 5 / 5 |
| 41 | 0.05 | 0.90 | 0 / 69 | 4.25% | 1 / 1 |

Under the full-bank rule alone, historical unseen tests give 140 errors
among 3,278 tentative acceptances (22.76% coverage). Restricted trials
give five errors among five tentative acceptances. After seeing calibration
failures, we added an experimental release veto for any false acceptance
on the masked calibration set. All three seeds fail it, so final coverage
is zero. This veto is a regression check, not a statistical guarantee.
Selection across seeds, repeated trials and changes in bank composition
are outside the nominal full-support confidence statement.

The first unseen draw averaged 0.745 ms p95 for V0 and 1.464 ms for
full guarded inference including the rejection decision. Two of three
seeds exceeded twice their own V0 p95. The test times all predictions
even if the final gate blocks them. Replay results matched batch selection.

## Comparing possible actions in the Tetris engine

Retrain the continuous hybrid on the same 2,688 training windows and
800 updates as before. Use 32 new engine sequences and 256 board positions.
Randomly sample four legal first placements and four legal continuations
per placement. The model receives the starting column heights and actions.
The engine determines feasibility and actual outcomes. It never gives
future heights to the predictor. Compare only the 16 sampled sequences.

Minimize the sum over both moves of mean height plus half the mean absolute
adjacent height difference. The greedy policy chooses the best predicted
first move and then its best predicted continuation. Planning minimizes
the predicted two-step total.

| Strategy | Actual cost | Gap to sampled optimum | Optimal plans / 768 |
| --- | ---: | ---: | ---: |
| Uniform expected cost | 6.520 | 0.875 | — |
| Greedy | 6.129 | 0.485 | 162 |
| Two-step plan | 6.091 | 0.446 | 176 |
| Engine optimum | 5.644 | 0 | 768 |

Planning reduces the mean gap by 7.95%. This is offline ranking with
known upcoming pieces and legal candidates. It does not measure full games.

## Transferring continuous dynamics to synthetic business text

The simulator has verification, approval and blocked flags plus completion,
harm and referral. Verify, request, commit and refer are symbolic state
updates. Completion requires verification and approval without a block.
An invalid commit marks harm. All terminal states absorb subsequent actions.
No external operations are possible. Score each state by 0.1 per fulfilled
prerequisite plus one for completion, minus two for harm, plus one for
referring blocked cases or minus 0.5 for unnecessary referral. Add the first
state utility and 1.5 times the second. Enumerate all 16 plans.

Use 768 training texts across invoice, return, account and booking. Test
384 shipment and subscription cases, then repeat with the same IDs and
flag order but replace all six status words with synonyms. All eight
Boolean combinations occur in training. The templates and transition
rules are shared. Results are repeated over three seeds.

V0 adapts its existing checkpoint to the first decision and four flags.
Both planners use frozen NCM context, a trainable text embedding and
new command and state adapters. The transfer arm loads the matching game
checkpoint into the hybrid dynamics block before fitting. The other arm
starts that block randomly. They train on identical sampled trajectories
and optimal action labels. All arms get 240 updates of 48 cases. Training
targets and inference compute differ between V0 and the planners. Only the
two planner runs isolate the effect of transferring weights.

| Arm | Optimal first % | Optimal plan % | Exact state % | Shifted first % | Shifted plan % |
| --- | ---: | ---: | ---: | ---: | ---: |
| V0 | 57.20 | — | — | 42.19 | — |
| Random dynamics initialization | 98.96 | 94.01 | 94.45 | 35.24 | 28.91 |
| Transferred dynamics | 98.44 | 96.53 | 97.04 | 36.98 | 31.94 |

An optimal first choice permits at least one optimal continuation. State
accuracy requires all six bits at a step across the 16 alternatives. The
transferred model's direct policy head reached 99.31% optimal first actions.
The reason to plan here is to evaluate entire sequences. Transferred plans
caused six simulated violations in 1,152 standard trials versus zero without
transfer, rising to 108 versus 85 after substitution. V0 made 72 invalid
first commits on standard text and eight after substitution. It produces
no second action in this comparison. The shift exposes brittle recognition
even though the underlying case states are unchanged.

## Reproduction

Follow the [previous recipe](refinement-results.md#reproduction) first.
Use CUDA PyTorch, the repository on PYTHONPATH and two OpenMP threads.

```sh
python scripts/horizon_official.py data/typed_decisions
python scripts/plan_world.py
python scripts/plan_cases.py
python scripts/plan_memory.py
```

The world script saves local weights under runs/planning for the text
script. Memory counts follow the table order. The accepted and errors
fields describe tentative routing, certified and bad include the release
veto. No data, weights or execution logs are included in Git.
