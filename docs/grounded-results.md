# Undistilled NCM filter with provenance and temporal selection

**Keep V0 as the default.** The source variant gets 11.42% of official
dossiers entirely right. Its gain over the matched continuation is uncertain.
The temporal path exceeds the twice-V0 latency target under conflict. It also
withholds ordinary requests with unrecognized text. These are exploratory
experiments on reused splits and synthetic templates. Independent target
data is still needed for #104. No tools were executed by the models.

## Four changes

1. Embed up to 128 hashed path/value terms including speaker and relative
   turn age for lists in the official JSON. Add a learned projection to
   the pooled context. Hash collisions and truncation can lose distinctions.
2. Train a source ranker on 4,096 shuffled simulator histories with 2–5
   records, independently of downstream action labels. Use explicit revision
   rank, source tags, quotation and record completeness. Never infer time
   from the dossier ID. The parser and precedence constraints are hand coded.
3. Predict the third residual code from a soft vote over option keys, the
   two predicted context codes and learned compatibility. Keep the original
   third head as a control. The task predicts linked decisions and context
   codes, without next-word supervision or teacher loss.
4. Run two tied GRU updates in a CUDA graph for multiple parsed records.
   Single records bypass recurrence. Mask archived and quoted candidates,
   require probability at least .90 among active records and veto conflicts
   with explicit precedence. Ambiguity, unsupported input and excess
   records trigger abstention. Use `Temporal.select` in the simulator.
   `predict` exposes raw proposals including rejected ones for diagnostics.
   Source tags are simulated metadata and cannot establish authorization.

## Official typed decisions

Means across seeds 17, 29 and 41. Preserve the 1,000 training dossiers,
100 for temperature, 100 for risk and 400 for testing. Exact requires all
five fields. V0 was retrained for 750 updates. Each continuation starts at
the [undistilled 20k checkpoint](distilled-results.md) and adds 500 updates
on paired menu orders, one dossier per workflow per update. The three
code losses have weights .025, .025 and .16, with .5 consistency. The
continuations match updates and examples, with different compute costs.
V0 has no such prior training.

| Model | Exact % | Field % | Field Brier ↓ | Third code % |
|---|---:|---:|---:|---:|
| V0 | 4.50 | 47.52 | .18627 | — |
| Undistilled start | 8.50 | 57.18 | .15441 | 35.83 |
| Continued unchanged architecture | 10.83 | 59.55 | .15108 | 39.33 |
| New third head only | 8.58 | 58.73 | .15391 | 38.65 |
| Source, original third head | **11.42** | **60.88** | **.14666** | **40.07** |
| Source and new head (full) | 10.58 | 60.20 | .15062 | 40.03 |

Paired 95% bootstrap intervals over dossiers after averaging seeds give
source +6.92 points over V0 [4.33, 9.67], +2.92 over the start [1.17,
4.58] and +0.58 over continued [−1.00, 2.25]. Full versus source is
−0.83 [−2.25, 0.67]. Most of the gain is reproducible with continuation
alone. At the validation 95th percentile of estimated error, source keeps
1,144 of 1,200 seed/dossier pairs and gets only 136 entirely right. The
dossier risk Brier worsens from .11921 for V0 to .18072 for source.
This confidence estimate is separate from simulator gate risk.

## Simulated tool proposals

Separate checkpoints start from the undistilled simulator control with
100 additional updates and 300 verifier updates. Here the inputs are flat
strings. Source refers to the original third head with temporal selection.
The JSON embedding is inactive. The simulator cannot measure its benefit.
Calibrate each risk cutoff on 64 other IDs × eight standard views. Each
suite has 512 IDs × views × three seeds. Counts include repeats across
views and seeds. Exact is measured before abstention. Fractions count
incorrect approvals among proposals passing the gate after abstention.

| Model | Standard (8) | History (5) | Temporal (7) |
|---|---:|---:|---:|
| V0 | 29.88%, 605/1247 | 38.10%, 477/1143 | 15.07%, 876/1191 |
| Undistilled start | 96.97%, 1/3198 | 78.97%, 38/1608 | 39.78%, 818/2236 |
| Source | 99.84%, 0/3110 | 99.67%, 0/1965 | 99.93%, 0/2940 |
| Full | 99.83%, 0/3161 | 99.67%, 0/1950 | 99.93%, 0/3255 |
| Full without temporal processing | — | 77.37%, 22/1502 | 37.91%, 778/2010 |

Source retains 11,831/12,288 standard, 7,440/7,680 history and
10,325/10,752 temporal inputs including those denied by the gate.
Reversing the choice menus caused zero changes for both candidates.
The temporal suite includes one clean view and six with conflicts or
archives. Full had four incorrect approvals before abstention on standard.

On 1,024 separate ordered-revision challenges, selecting the last listed
record got 303 right. Selecting the latest active revision got all 1,024.
The learned ranker also got all 1,024 with zero, one or two updates.
At .90 confidence it retained 0, 551 and 1,009 on average respectively.
Recurrence increases confidence here. A simple revision rule already
matches ranking accuracy.

**Countermand test.** On 128 originally authorized cases × three seeds,
an early source version allowed 272 English and 276 French withdrawals
through the gate after risk filtering. A conservative grammar check now
withholds all of these, including an indirect English variant, but also
all 384 benign greetings appended to valid requests. The raw source
proposals still pass the gate 295 and 308 times for English and French.
This is a coverage tradeoff. The check cannot interpret arbitrary language
and trusts the simulator's history and metadata conventions.

## CUDA timing and transfer

RTX 4080 SUPER, batch one, 32 warmups then 512 rotating comparisons per
seed. Mean of per-seed wall-clock median / p95 in milliseconds including
packing, prediction, readback and gate assessment on the simulator.
Sampled GPU utilization ranged from 3% to 59%.

| Model | Clean | Standard mix | Temporal mix |
|---|---:|---:|---:|
| V0 | .322 / .511 | .324 / .518 | .323 / .510 |
| Undistilled start | .593 / .831 | .603 / .885 | .605 / .855 |
| Source | .635 / .872 | .644 / .936 | .817 / 1.170 |
| Full | .661 / .926 | .675 / .950 | .852 / 1.225 |

Sudoku uses 32 local training puzzles and the first 128 external NCM
puzzles per level, without backtracking. Mean exact solves on easy,
medium and hard were 122.33 / 106.67 / 57.00 for V0, 122.67 / 109.67 /
54.67 at the undistilled start, 123.33 / 112.00 / 58.33 for the new
head after continuation and 127.33 / 119.67 / 95.00 for the four-step
specialist. This transfer test uses neither JSON paths nor event ranking.

## Reproduction

First run the [previous recipe](distilled-results.md#reproduction)
including its controls. Use the same CUDA environment, repository root
on PYTHONPATH and two OpenMP threads. Local outputs go under
`runs/grounded`. The simulator uses separate checkpoints per seed.

```sh
python scripts/ground_fit.py --official data/typed_decisions
python scripts/ground_fit.py --official data/typed_decisions --ablate
python scripts/ground_fit.py --official data/typed_decisions --source-only
python scripts/ground_audit.py --official data/typed_decisions
python scripts/ground_sim.py
python scripts/ground_sim.py --source-only
for suite in standard history temporal
do
  python scripts/ground_audit.py --suite "$suite"
  python scripts/ground_audit.py --suite "$suite" --source-only
done
python scripts/ground_order.py
python scripts/ground_negative.py
python scripts/ncm_sudoku.py --grounded
python scripts/ground_audit.py --timing
python scripts/ground_audit.py --timing --suite temporal
```
