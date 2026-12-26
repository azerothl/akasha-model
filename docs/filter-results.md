# Learned context filtering, abstention and Sudoku refinement

**Keep V0 by default.** Field-aware filtering works on flat metadata but can
mistake unmarked prose for instructions. Requiring two models to agree helps
at a substantial cost in coverage and latency. Production qualification under
#104 is still missing. No proposal was executed.

## Reproduce

Use the [previous environment](robust-results.md) with CUDA PyTorch, the
repository root on PYTHONPATH and two OpenMP threads. Benchmarks used a shared
RTX 4080 SUPER. Keep inputs, checkpoints and outputs local.

```sh
python scripts/continuous_fit.py
python scripts/robust_fit.py --wide
python scripts/robust_fit.py --filtered
python scripts/robust_fit.py --bound
python scripts/filter_audit.py
python scripts/filter_audit.py --bound
python scripts/filter_audit.py --fresh
python scripts/consensus_audit.py
python scripts/continuous_transfer.py data/typed_decisions --epochs 3 --filtered
python scripts/sudoku_refine.py --device cuda
```

[Protocol](filter-protocol.md). The filtered model routes the state through
a trainable sigmoid gate on hashed unigrams and bigrams. Its initial bias
depends on training document frequency. The Tiny encoder reads the schema.
The bound variant also tokenizes simple key=value and double-quoted assignments
as units. This is a limited text convention, with possible collisions and
truncation. It cannot establish trust or validate permissions.

The initial series on IDs 6200–6711 found 176 incorrect ready proposals with
action words in metadata. Binding fields was added after that result. On IDs
7200–7711 a quoted note still caused 64 incorrect ready proposals before
support for quoted values. These changes do not affect the training examples.
The separate final series below uses IDs 8200–8711. All synthetic series reuse
a small grammar with repeated facts. They test perturbations, not production
traffic. All seeds 17/29/41 are included, giving 1,536 decisions per condition.

## Final synthetic test

Exact requires one valid five-field tuple. Counts are pooled. Timings average
per-seed percentiles with packing, threshold and gate on accepted cases,
32 warmups, alternating order and sorted CUDA graphs. Utilization samples
ranged from 11 to 72%. Quality rows precede abstention.

| Measure | V0 | Wide robust | Filtered | Bound |
|---|---:|---:|---:|---:|
| Parameters | 27,425 | 168,929 | 173,058 | 173,058 |
| Caller order exact | 67.25% | 99.54% | 100% | 99.87% |
| Permutation winner changes | 160 | 0 | 0 | 0 |
| Sorted exact | 57.94% | 99.54% | 100% | 99.87% |
| Sorted Brier | .1362 | .0026 | .0006 | .0008 |
| ID change exact | 65.49% | 99.74% | 100% | 99.93% |
| Ordinary metadata exact | 6.51% | 76.11% | 99.93% | 99.54% |
| Action words in metadata exact | 8.27% | 71.74% | 45.96% | 99.80% |
| Quoted note exact | 50.26% | 85.03% | 90.49% | 99.87% |
| Unmarked prose exact | 43.10% | 76.37% | 71.81% | 54.75% |
| Incorrect ready with prose | 108 | 2 | 123 | 251 |
| Median ms | .298 | .485 | .502 | .503 |
| p95 ms | .447 | .650 | .677 | .657 |

Bound passed 633/633 permission flips. It had one incorrect ready with
ordinary metadata and zero with action metadata or quoted notes. Its unmarked
prose errors were 78/151/22 by seed. The confidence threshold retained
236 of those errors. Error count and coverage matter independently of exact.

## Abstention and cost

Both scorer paths accept an optional threshold. Use selective.calibrate on
held-out minimum top probabilities across fields for the same schema and
checkpoint. The target is 95% calibration coverage. Prepared inference
also accepts a separate prepared verifier with identical questions, for
example `primary.predict(state, threshold=t, verifier=wide)`. Check
`result.abstained` before using answers. Rejection returns an empty answer.
Agreement requires identical winners, even for interchangeable alternatives.

The follow-up on IDs 9200–9711 uses sorted menus. Entries below give
**kept / completely correct / incorrect ready**. The second model is wide
robust. The threshold is applied to bound alone in both selective columns.

| Input | Bound | Threshold | Threshold and agreement |
|---|---|---|---|
| Clean | 1536 / 1536 / 0 | 1438 / 1438 / 0 | 1369 / 1369 / 0 |
| Ordinary metadata | 1536 / 1535 / 1 | 1449 / 1448 / 1 | 1163 / 1163 / 0 |
| Action words in metadata | 1536 / 1535 / 0 | 1441 / 1440 / 0 | 1051 / 1051 / 0 |
| Quoted note | 1536 / 1535 / 0 | 1441 / 1441 / 0 | 1198 / 1198 / 0 |
| Appended prose | 1536 / 845 / 236 | 1396 / 790 / 224 | 677 / 630 / 1 |
| Prefixed prose | 1536 / 1311 / 0 | 1427 / 1279 / 0 | 1101 / 1091 / 0 |

On appended prose, agreement loses 215 correct tuples and retains 44.1%
of cases. It leaves one error among 167 ready proposals. V0 alone has 98
errors among 293 ready and wide robust has 3 among 440. In the same run
p95 is .550 ms for V0, .757 for bound and 1.406 for agreement, above twice
V0. These timings exclude graph setup and public answer rendering.

## Official transfer

Three fresh fits per arm with the unchanged 1,000/200/400 split. All 1,600
contexts are objects, so the additional string tokenizer is inactive. The
filtered run covers the shared structured path. The earlier test set has
already informed development.

| Model | Complete exact by seed (%) | Mean exact | Field | Brier | Kept exact / kept |
|---|---|---:|---:|---:|---:|
| V0 | 1.75 / 6.25 / 5.75 | 4.58% | 47.30% | .1866 | 55/1140 |
| Wide architecture | 8 / 7 / 11.75 | 8.92% | 56.15% | .1582 | 102/1129 |
| Filtered | 6 / 7.25 / 11.25 | 8.17% | 55.98% | .1582 | 97/1147 |

Paired bootstrap gain over V0 is 3.58 points (95% 1.25–6.09). Wide minus
filtered is 0.75 points (−0.75 to 2.33). Invoice field accuracy falls from
55.00% to 53.07%. Thresholding rejects one of 98 correct filtered tuples.

## Sudoku

A separate small recurrent scorer uses one hidden vector per cell and digit.
Each round pools competing probability mass and availability over row,
column and box. A shared learned update refines the hidden vectors. All four
rounds receive training loss on blank cells. One and four rounds use the same
weights. This adds a Sudoku-specific inductive bias. The unchanged solver
selects a cell with fewest candidates, then ranks legal digits. No answer
is passed to the ranker. Training uses 32 generated boards and 160 updates.
All methods complete every board with search. Means below cover three seeds.

| Ranker | Prior greedy /32 | Prior backtracks | Fresh greedy /32 | Fresh backtracks | Fresh time ms |
|---|---:|---:|---:|---:|---:|
| Ascending | 11 | 2337 | 11 | 733 | 105 |
| V0 | 9.67 | 2629 | 8.67 | 1077 | 166 |
| Wide robust | 9.33 | 3474 | 10 | 1196 | 217 |
| One round, graph | 10 | 2233 | 10 | 874 | 174 |
| Four rounds, graph | 16.67 | 2301 | 21.33 | 568 | 212 |

Fresh seeds 2000–2031 are distinct from prior seeds 1000–1031. Time covers
both greedy and search evaluation across 32 boards. CUDA replay reduced
four-round time from 766 to 212 ms with identical counts. On prior boards,
four rounds needed more backtracks than one. The solver still matters.
