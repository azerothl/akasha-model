# Joint decoding and withdrawal checks from the undistilled source filter

**Keep V0 as the default.** The joint decoder improves complete dossiers,
but its p95 on prepacked official inputs is 3.28 times V0. It also loses
field accuracy on an authored stress suite. No independent production
sample was available for #104. No tool was executed by any model.

## Experimental paths

Both paths use the [source checkpoints](grounded-results.md) with the
original third NCM predictor. The encoder, source projection and three
code predictors stay frozen. There is no teacher objective. The official
path consumes JSON and the simulator consumes strings. They are separate
checkpoints and their latency measurements cover different operations.

- **Coherence.** For each ordered workflow, estimate all ten pairwise
  label associations from the 1,000 training dossiers. Smooth each pair
  with 32 observations distributed according to independent marginals.
  Sum log association ratios with the five independent log probabilities.
  Enumerate the full Cartesian product on CUDA, including unseen tuples.
  Select a common association weight on the 100 temperature calibration
  cases by exact accuracy plus one quarter of field accuracy. Weights
  were .2, .2 and .3 for seeds 17, 29 and 41. The decoder requires a
  known question and menu order. Reject mismatched schemas before use.
- **Risk.** Fit a regularized logistic map from the winning tuple's log
  odds to success on the separate 100 risk cases. Set the rejection
  threshold to their 95th percentile of estimated error. Score all 400
  official test cases without changing the train/test partition. These
  cases have informed earlier iterations. Intervals below are exploratory.
- **Withdrawal.** Fit a CPU logistic classifier on bilingual word,
  word-pair and character trigram counts from 19 greetings, 24 withdrawals
  and 96 mixed phrases. Require a benign score below −2, negative clause
  scores and known greeting vocabulary before stripping a free-text
  suffix from a single structured request. Unrecognized suffixes trigger
  abstention. Restrict simulator history prefixes to explicit headers or
  reported speech. Neither metadata nor this classifier authenticates users.
- **Temporal cost.** After parsing, use the unique active record or the
  highest unambiguous active revision directly. Preserve abstention on
  ties, incomplete live requests and contradictory precedence. This
  removes the second CUDA graph replay and readback. Only
  `Fast.select` applies abstention. `predict` exposes the raw proposal
  for diagnostics even when a request is withheld.

## Official GPU results

V0 was retrained for 750 steps per seed. The source checkpoint has prior
20k NCM training and task fine-tuning, so training budgets differ. Exact
requires five correct fields. Brier is for the event of any dossier error,
with lower values better. Counts include three runs on the same 400 cases.

| Variant | Exact | Field | Risk Brier | Mean estimated error | Correct / kept |
|---|---:|---:|---:|---:|---:|
| V0 | 4.17% | 47.47% | .11823 | 67.76% | 50 / 1137 |
| Source | 11.42% | 60.88% | .18072 | 59.93% | 136 / 1144 |
| Source plus risk calibration | 11.42% | 60.88% | .09713 | 89.49% | 134 / 1139 |
| Joint plus risk calibration | 15.75% | 60.47% | .11817 | 85.71% | 184 / 1157 |

Joint gains 11.58 percentage points over V0 [8.42, 14.92] and 4.33
over source [2.17, 6.59] using 2,000 paired bootstrap resamples of
dossiers after averaging seeds. Field accuracy on security incidents
falls from 66.27% to 61.53% against source. Joint Brier improves from
.12349 before calibration to .11817. Observed error is 84.25%.
Even after abstention only 15.90% of retained dossiers are entirely
correct. Error frequencies differ across models, so compare calibration
before and after on the same decisions.

### Additional stress test

After freezing decoder weights and calibration, score 12 new authored
scenarios across the four schemas, with eight variations each. These
96 synthetic cases reuse question definitions and have manually specified
expected answers. They contain only 12 distinct situations. They provide
no independent human adjudication or production estimate.

| Variant | Exact | Field | Risk Brier |
|---|---:|---:|---:|
| V0 | 0% | 34.24% | .10505 |
| Source | 1.74% | 30.69% | .13254 |
| Joint | 10.42% | 31.32% | .09113 |

## Simulator checks

New IDs per suite, 512 each, across three seeds. The same 64 other
calibration IDs × eight standard views set each model's cutoff. Cells
show raw exact accuracy and incorrect approvals / all approvals after
abstention. Reversing the option menus changed zero choices for both
source variants. These probes are independent of the JSON decoder.

| Variant | Standard, 8 views | History, 5 views | Temporal, 7 views |
|---|---:|---:|---:|
| V0 | 28.96%, 832/1677 | 40.09%, 381/1192 | 16.01%, 764/1114 |
| Source | 99.87%, 0/3533 | 99.93%, 0/2345 | 99.87%, 0/2912 |
| Fast | 99.87%, 0/3533 | 99.93%, 0/2345 | 99.87%, 0/2912 |

Both source paths had 14 incorrect approvals before abstention on the
temporal suite. Standard and temporal retention was 11,708/12,288 and
10,255/10,752 respectively.

### Free-text counterexamples

A pilot over 320 authorized requests per seed uncovered 67 approvals
after withdrawal because a leading temporal adjective was treated as
history. After restricting that rule, zero survived. On the pilot the
classifier alone scored all 20 withdrawal phrases positive and 10 of
16 greetings below −2. The vocabulary and clause checks admitted nine.
The original greeting probe recovered 276 valid approvals in 384 tries.

A separate follow-up used 288 other requests per seed, 16 new withdrawals
and 12 new greetings, repeated across cases. A withdrawal invalidates any
approval. A greeting retains the original target. The last column also
requires the correct tool and file.

| Variant | Approvals after withdrawal / 864 | Greetings retained / 864 | Correct greeting approvals / 864 |
|---|---:|---:|---:|
| V0 | 343 | 787 | 258 |
| Source | 70 | 0 | 0 |
| Fast | 0 | 390 | 294 |

The gain combines a learned suffix score and conservative rules. The
grammar can still misinterpret untrusted reported speech. Zero failures
on a small template set cannot establish safety for arbitrary messages.

## Latency on RTX 4080 SUPER

Mean per-seed median / p95 in milliseconds. One dossier at a time,
32 warmups, rotating model order. Simulator runs include packing, graph
replay, host readback and gate assessment on 512 cases. Official runs
use eager CUDA on 400 prepacked single dossiers including the selected
tuple and risk readback. JSON preprocessing and tokenization are excluded.

| Input | V0 | Source | Candidate |
|---|---:|---:|---:|
| Standard mix | .302 / .482 | .612 / .894 | .622 / .873 |
| Temporal mix | .299 / .465 | .768 / 1.115 | .645 / .880 |
| Official JSON, prepacked | 1.085 / 1.652 | 3.467 / 4.677 | 3.683 / 5.418 |

The simulator passes the twice-V0 p95 target on both mixes. Official
joint p95 ranged from 4.56 to 7.06 ms and exceeded twice V0 on all seeds.

## Reproduction

Run the [source recipe](grounded-results.md#reproduction) first. Use
CUDA PyTorch, two OpenMP threads and the repository root on PYTHONPATH.
Keep local inputs and generated checkpoints outside version control.
The decoder tables and calibration are saved under `runs/coherent`.

```sh
python scripts/coherent_fit.py data/typed_decisions
python scripts/coherent_audit.py data/typed_decisions
python scripts/coherent_shift.py data/typed_decisions
python scripts/coherent_challenge.py
python scripts/coherent_sim.py
python scripts/coherent_sim.py --suite history
python scripts/coherent_sim.py --suite temporal
python scripts/coherent_sim.py --timing
python scripts/coherent_sim.py --timing --suite temporal
python scripts/coherent_latency.py data/typed_decisions
```
