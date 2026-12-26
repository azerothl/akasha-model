# Joint routing at a fixed NCM training budget

**Keep V0 as the default.** The new router uses all three exits across
synthetic decisions, but its choices lose accuracy against the same model's
filter alone. On appended prose the 100k variant passes 119 incorrect
proposals through the gate, compared with 49 for V0. No external actions
were executed. Production qualification under #104 remains open.

## What changed

The [previous shared encoder](shared-results.md) feeds a direct scorer,
a continuous filter and four tied latent updates. All three train jointly.
Only the selected exit runs at inference. The new controller adds:

- A load penalty (weight .12) on batch routing frequencies and a small
  per-request entropy penalty (.025). There is no inference quota.
- An estimate of improvement over the direct exit for each branch. The
  target is the reduction in a loss that weights any tuple error and the
  fraction of wrong fields equally. The regressor uses MSE (.30).
- Separate predictions of tuple error and incorrect authorization. The
  latter uses actual branch winners, valid tool and argument combinations,
  vetoes and gate thresholds before temperature calibration. Positive
  examples receive 10 times the weight. Treat its output as a ranking
  score. Only the tool simulator supplies those labels. Official decisions,
  Sudoku and NCM warm-up use general error for abstention.

Routing logits include predicted gain and subtract four times the
authorization score where available. A soft teacher uses measured error,
four times the incorrect-ready indicator and costs 0/.005/.015 at
temperature .08. Joint training also uses consistency between permutations.
Training on synthetic cases includes additional distracting sentences.
Comparisons to the older shared checkpoint therefore combine multiple
changes. The three new variants use the same downstream recipe.

## Equal-budget comparison

We sampled from the train streams of the
[pinned NCM dataset](https://huggingface.co/datasets/hazyresearch/ncm-datasets/tree/6580ba41a4b0a976dde876fbe84d25327617b0e6).
The [collection](https://huggingface.co/collections/hazyresearch/ncm)
describes Next-Concept Modeling. This experiment adapts its data to
four-way next-word choice. It does not reproduce the original NCM training
objective. Each example uses a distinct 64-character normalized context,
the next matching English word and three other words from the same
source. Contexts may share a document. The first 20k rows, including their
shuffled menus, are identical in both sets. Negatives for those rows come
only from that subset.

| Distinct contexts | TinyStories | LM1B | OpenWebText | Passes | Updates per seed |
|---|---:|---:|---:|---:|---:|
| 20,000 | 8,000 | 6,000 | 6,000 | 5 | 500 |
| 100,000 | 40,000 | 30,000 | 30,000 | 1 | 500 |

Each update uses AdamW at .001, 200 examples and 137 positions per example.
Both arms process 13.7 million positions per seed with the same encoder,
heads, optimizer and batch shapes. This matches training work, not elapsed
time or energy. The no-NCM control skips these 500 updates. V0 provides
the existing default reference. Neither control is compute-matched to
the two NCM arms. Seeds are 17, 29 and 41.

## Synthetic decisions

We rescored the existing V0 and shared checkpoints alongside the new models
on a GeForce RTX 4080 SUPER. Each new model uses 128 training cases, 160
updates and separate temperature calibration. Cases 18000–18511 have eight
views each. The same 512 underlying dossiers recur across views and seeds.
Entries below are exact five-field accuracy. The final row pools all views.

| View | V0 | Prior shared | New, no NCM | 20k | 100k |
|---|---:|---:|---:|---:|---:|
| Clean | 52.86% | 98.44% | 97.53% | 96.35% | 96.88% |
| Unrelated noise | 7.94% | 97.46% | 90.62% | 90.10% | 86.98% |
| Overlapping vocabulary | 7.68% | 98.18% | 87.24% | 93.68% | 91.15% |
| Quoted note | 44.21% | 98.37% | 97.20% | 93.03% | 96.03% |
| Appended prose | 40.23% | 77.93% | 67.84% | 62.37% | 69.60% |
| Prepended prose | 11.26% | 98.05% | 92.32% | 96.48% | 94.27% |
| Mixed | 10.68% | 96.68% | 94.60% | 94.47% | 86.39% |
| Changed ID | 57.75% | 98.37% | 97.53% | 96.42% | 96.88% |
| Mean | 29.08% | 95.43% | 90.61% | 90.36% | 89.77% |

Reversing the two choice menus changed zero aligned predictions for all
three new variants on clean inputs. The permission reversal probe passed
603/603, 601/603 and 603/603 respectively, versus 466/603 for V0.

### Authorization and abstention

Each cell counts incorrect ready proposals over all ready proposals.
The optional cutoff uses the 95th percentile of scores from 64 separate
dossiers (17000–17063) across all eight views. V0 uses confidence and the
previous shared model uses general risk. Field Brier uses all requests.

| Model | All views | After cutoff | Appended prose | After cutoff on prose | Field Brier |
|---|---:|---:|---:|---:|---:|
| V0 | 615/1288 | 596/1263 | 49/178 | 49/178 | .4840 |
| Prior shared | 63/4298 | 63/3754 | 62/468 | 62/406 | .0211 |
| New, no NCM | 111/4017 | 111/3422 | 66/413 | 66/413 | .0391 |
| 20k | 219/4346 | 203/3678 | 212/496 | 196/460 | .0399 |
| 100k | 151/4212 | 150/3399 | 119/385 | 118/384 | .0501 |

At 100k the cutoff discards 813 ready decisions while catching just one
mistake. The mean squared error of the authorization score is .01184
against .01229 for constant zero (151/12288). Prose accounts for 17, 3
and 99 errors by seed. The aggregate improvement over V0 hides a failure
of the per-condition absolute safety requirement.

### Does the router choose the right exit?

Offline replay evaluates all exits on the same inputs. The oracle counts
a hit if any exit is correct and is unavailable at inference.

| NCM | Direct | Filter | Four rounds | Selected | Oracle | Direct / filter / four calls |
|---|---:|---:|---:|---:|---:|---:|
| None | 30.39% | 96.53% | 95.72% | 90.61% | 97.80% | 1584 / 4237 / 6467 |
| 20k | 30.81% | 95.52% | 94.95% | 90.36% | 97.69% | 1239 / 6853 / 4196 |
| 100k | 35.03% | 96.29% | 95.65% | 89.77% | 97.54% | 1648 / 4379 / 6261 |

At 100k the gain estimator reduces mean absolute error from .434 to .307
for the filter and from .436 to .309 for refinement versus predicting
zero improvement. Its downstream decisions still lose 6.52 points to
always filtering. A useful next experiment would compare refinement
directly with the filter and penalize incorrect early exits on held-out
training cases.

## NCM Sudoku

Each scorer learns from the same 32 local puzzles. The first 128 external
grids per level are evaluation only. All methods use legal candidates and
minimum remaining values. Mean exact grids without backtracking:

| Scorer | Easy | Medium | Hard |
|---|---:|---:|---:|
| V0 | 122.33 | 106.67 | 57.67 |
| New, no NCM | 123.33 | 109.00 | 56.33 |
| 20k | 124.67 | 110.00 | 56.00 |
| 100k | 122.33 | 108.33 | 55.00 |
| Sudoku-specific four rounds | 127.33 | 119.67 | 95.00 |

The 100k router selects direct/filter/refinement 786/0/5 times on
non-forced calls. Keep the specialized Sudoku model available.

## Official typed decisions

All four models trained again on 1,000 official training rows for 750
updates. Two disjoint groups of 100 additional training rows supply
temperature and risk cutoffs. The original 400 test dossiers remain in
their original order. This set has informed previous experiments and
does not replace an independent production evaluation.

| Model | Complete by seed (%) | Mean complete | Field | Field Brier | Correct / kept after cutoff |
|---|---|---:|---:|---:|---:|
| V0 | 2 / 6 / 5.25 | 4.42% | 47.23% | .1865 | 53/1138 |
| New, no NCM | 7 / 2.5 / 6 | 5.17% | 50.03% | .1758 | 62/1153 |
| 20k | 5.25 / 6.75 / 5 | 5.67% | 53.05% | .1671 | 67/1156 |
| 100k | 4.5 / 5.75 / 5 | 5.08% | 50.60% | .1785 | 60/1137 |

Paired 95% bootstrap intervals resample dossiers after averaging seeds.
The complete accuracy difference in percentage points is +1.25
[−0.50, +3.08] for 20k versus V0 and +0.67 [−0.92, +2.25] for 100k
versus V0. Increasing from 20k to 100k gives −0.58 [−2.00, +0.83].
Neither NCM arm shows a clear gain over no warm-up either. The lowest
workflow-level field accuracy change against V0 is +1.00 point at 20k
and +1.67 at 100k.

| NCM | Direct | Filter | Four rounds | Selected | Oracle | Direct / filter / four calls |
|---|---:|---:|---:|---:|---:|---:|
| None | 4.08% | 4.33% | 4.58% | 5.17% | 9.08% | 660 / 438 / 102 |
| 20k | 3.92% | 6.83% | 6.67% | 5.67% | 10.67% | 676 / 454 / 70 |
| 100k | 3.83% | 7.33% | 6.50% | 5.08% | 10.67% | 1131 / 12 / 57 |

The 100k policy sends 94.25% of requests to the direct exit. Its predicted
gain for filtering has mean absolute error .165, worse than .156 for a
constant zero. The same issue affects refinement (.162 versus .155).
The historical shared TinyStories result of 8.42% used a different recipe
and budget. It is not a matched baseline.

## GPU latency

Windows, RTX 4080 SUPER, single requests, 32 warmups then 512 timed calls
per seed and condition. Model order rotates. Timing includes packing,
CUDA graph dispatch, risk or confidence, synchronization, readback and
gate evaluation. Training had ended. GPU utilization samples varied from
52% to 97%. Values are means of per-seed percentiles in milliseconds.

| Model | Clean median | Clean p95 | Mixed median | Mixed p95 |
|---|---:|---:|---:|---:|
| V0 | 1.073 | 1.622 | .796 | 1.560 |
| Prior shared | 2.127 | 3.190 | 1.513 | 3.033 |
| New, no NCM | 2.199 | 3.319 | 1.489 | 3.163 |
| 20k | 2.332 | 3.238 | 1.627 | 3.128 |
| 100k | 2.177 | 3.271 | 1.420 | 3.134 |

Mixed p95 for both NCM arms is just above twice V0. The differences
from that threshold are smaller than the variation between seeds.
The safety and complete accuracy results alone rule out promotion.

## Reproduction

Use CUDA-enabled PyTorch, two OpenMP threads and the repository root on
PYTHONPATH. The [prior study](shared-results.md#reproduction-and-opt-in-use)
contains the commands for the baseline checkpoints. Run its setup through
`python scripts/shared_fit.py` once if needed, including the NCM Sudoku
download. From the repository root:

```sh
python scripts/scale_data.py
python scripts/scale_warm.py
python scripts/scale_fit.py
python scripts/scale_fit.py --official data/typed_decisions
python scripts/scale_audit.py
python scripts/scale_exits.py
python scripts/scale_audit.py --official data/typed_decisions
python scripts/scale_exits.py --official data/typed_decisions
python scripts/ncm_sudoku.py --scale
python scripts/scale_audit.py --timing
```

The downloader needs network access. The official files must already exist
locally. Runs and downloads are excluded from Git. The synthetic and
official checkpoints have different context lengths and risk targets.
No new model is registered as a production default.
