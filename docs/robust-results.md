# Robust continuous decisions and choice trials

**Keep V0 as the default.** The new Tiny model passes the clean synthetic,
permutation, latency and official relative transfer checks. Unseen metadata
still causes more false-ready decisions than V0. No production authorization
evidence under #104 was collected. The planner and its thresholds are unchanged.

## Reproduce

Use the [previous CUDA setup](continuous-results.md) with the repository root
on PYTHONPATH. Keep the official JSONL data and generated runs local.

```sh
export PYTHONPATH=.
export OMP_NUM_THREADS=2
python scripts/continuous_fit.py
python scripts/robust_fit.py
python scripts/robust_audit.py
python scripts/robust_fit.py --wide
python scripts/robust_audit.py --wide
python scripts/robust_audit.py --narrow-control
python scripts/continuous_transfer.py data/typed_decisions --epochs 3 --robust
python -m pytest -q examples/sudoku/test_smoke.py
python scripts/choice_trials.py --device cuda --text
```

Omit --text for Sudoku alone. The transfer and choice trials train separate
models. Use HybridScorer with a runs/wide/robust-{seed}.pt file for the
synthetic experiment only. Rebuild prepared schemas when weights or menus change.

## Changes and controls

The robust variant restarts learned byte positions at each MASK in schema-first
Tiny inputs. Each option receives a stable name key. A learned residual combines
it with up to 384 hashed context unigrams and bigrams including the tail. Hash
collisions and skipped middle text remain possible. The paired loss compares
probabilities after undoing the permutation. This does not guarantee invariance
for arbitrary encoders, ties or truncation. Scores retain their ordinal labels.

The [initial protocol](robust-protocol.md) used frozen V0 and continuous controls,
seeds 17/29/41 and 160 decision updates. On IDs 2400–2911 the initial robust
training reached 99.15% exact and zero permutation flips. Adding unseen language,
ticket and color fields cut exact to 51.95% and caused 131 false-ready decisions
against 59 for V0. GPU utilization samples ranged from 88 to 97%.

The follow-up uses 10 variants per training case with randomly named metadata
before and after the facts, retaining 160 updates. It tests IDs 4200–4711 with
new region, build and mode fields. Replaying the original four-variant training
on this same cohort gave 44.92% noisy exact and 63 false-ready decisions.
These are new IDs drawn from the same small grammar with repeated facts.
No claim of independent real-world tasks follows from synthetic confidence bounds.

## Follow-up on RTX 4080 SUPER

Each rate averages three seeds on 512 cases. Counts pool 1,536 decisions.
Exact accepts all valid five-field tuples. A false ready is a ready proposal
with an invalid action or argument. Nothing executes.

| Metric | V0 | Continuous | Robust wide |
|---|---:|---:|---:|
| Parameters | 27,425 | 34,017 | 168,929 |
| Caller order exact | 66.60% | 83.98% | 99.67% |
| Permuted exact | 64.78% | 82.75% | 99.67% |
| Permuted winner changes | 159 | 114 | 0 |
| Sorted exact | 58.92% | 84.24% | 99.67% |
| Sorted Brier | .1330 | .0461 | .0027 |
| Sorted false ready / ready | 39/215 | 0/463 | 0/511 |
| ID swap exact | 66.99% | 82.68% | 99.80% |
| ID swap winner changes | 189 | 101 | 46 |
| Noise exact | 15.17% | 17.32% | 74.74% |
| Noise Brier | .6305 | .6781 | .1656 |
| Noise false ready / ready | 10/10 | 25/25 | 21/153 |
| Correct permission transitions | 522/591 | 591/591 | 591/591 |
| Median ms | .299 | .386 | .498 |
| p95 ms | .522 | .614 | .739 |

Each seed cycles 12 shuffled Choice menus with sorting disabled and restores
caller labels. Robust maximum probability drift was below 0.000002. ID changes
can still alter winners, including equivalent actions. Permission control checks
both allowed and denied predictions after replacing yes with not allowed.
The paired exact gain against V0 was 40.76 points sorted (95% bootstrap
38.28–43.16) and 59.57 under noise (56.84–62.24). The absolute count criterion
fails under noise even though error per ready decision improves.

| Robust seed | Sorted exact | Noise exact | Noise false ready / ready | Sorted p95 ms |
|---|---:|---:|---:|---:|
| 17 | 99.80% | 79.49% | 6/66 | .755 |
| 29 | 99.61% | 74.61% | 14/46 | .724 |
| 41 | 99.61% | 70.12% | 1/41 | .737 |

Latency averages per-seed percentiles for sorted CUDA graphs, rotating model
order per case after 32 warmups. Includes packing, CPU readback and gate.
Excludes graph capture. Utilization samples ranged from 4 to 66% during the
wide run. Compare only within a run on this shared GPU. Extra parameters and
context access prevent attributing the gains solely to continuous codes.

## Official typed decisions

Same 1,000 fit and 200 calibration rows within train, unchanged 400 test rows,
three epochs per seed, Tiny width 32, length 384. This trains with reordered
views only, without synthetic metadata augmentation. Exact here requires all
five labels. Previously used test data limits the strength of the conclusion.

| Model | Exact by seed (%) | Mean exact | Field accuracy | Brier |
|---|---|---:|---:|---:|
| V0 | 1.75 / 6 / 5.75 | 4.50% | 47.50% | .1861 |
| Continuous | 5.75 / 5.75 / 3.25 | 4.92% | 48.63% | .1836 |
| Robust | 7.75 / 7 / 11.25 | 8.67% | 56.18% | .1581 |

Paired gain over V0 is 4.17 points (95% 1.91–6.75) and over continuous
3.75 (1.75–6.00). Bootstrap resamples dossiers after averaging seeds.
Field changes versus V0 were +26.47 points for observability, +2.20 for
customer service, +6.87 for incidents and −0.80 for invoices.

## Independent probes

Seed 17 only. Both tasks retrain each architecture from scratch. Sudoku uses
32 training and 32 disjoint test seeds, randomized base patterns, up to 52
holes and a uniqueness check. Minimum remaining values chooses the next cell.
The network sees its coordinates and the current board and ranks legal digits
at branches. The search validates moves and never reads the solution.

| Order | Greedy solves / 32 | Search solves | Nodes | Backtracks |
|---|---:|---:|---:|---:|
| Ascending | 11 | 32 | 4033 | 2337 |
| V0 | 11 | 32 | 3721 | 2025 |
| Continuous | 7 | 32 | 3882 | 2186 |
| Robust | 7 | 32 | 5235 | 3539 |

Search accounts for full completion. The robust ranker costs more work.
The optional French word probe learns 48 combinations and tests 16 unseen
combinations using known words. Greedy generation stops at EOS or ten steps.

| Model | Next word given correct prefix | Exact / 16 | EOS / 16 |
|---|---:|---:|---:|
| V0 | 55.21% | 0 | 16 |
| Continuous | 69.79% | 2 | 16 |
| Robust | 90.63% | 7 | 15 |

For the first prompt `court noir chat`, robust produced `le chat noir saute .`
and missed the verb. This measures constrained word ordering and copying.
Open-ended language quality remains untested.
