# Learned dispatch for Tiny decisions

**Keep V0 by default.** Learned routing improves official complete accuracy
and saves time compared with always refining. It misses the incorrect-ready
criterion on unstructured text. Confidence rejection does not close the gap.
The real-world qualification required by #104 is still unavailable. Nothing
was executed from model proposals.

## Reproduction

Use the [filtering environment](filter-results.md), CUDA-enabled PyTorch,
two OpenMP threads and the repository root on PYTHONPATH. Data, predictions,
router files and model weights stay under local data/ and runs/ directories.

```sh
python scripts/continuous_fit.py
python scripts/robust_fit.py --bound
python scripts/route_fit.py
python scripts/route_fit.py --official data/typed_decisions
python scripts/route_transfer.py data/typed_decisions
python scripts/route_audit.py
python scripts/route_sudoku.py
```

[Protocol](routing-protocol.md). The three experts are V0, the bound continuous
filter and a continuous residual model with four tied latent updates. The last
uses byte context plus field-bound features, linked option exchange and a shared
nonlinear update. Its synthetic training includes prose augmentation. These
are complete recipes. The experiment cannot isolate the effect of recurrence
from training or representation changes. Prepared inference skips unused
intermediate heads. All weights stay resident, only one expert runs per call.

An inexpensive CPU tree splits on length, counts of fields and punctuation
and a 32-bin histogram of words outside simple assignments. It regresses
the cost of each expert relative to the cheapest observed action. Each leaf
selects the lowest mean cost. No option position, label, test ID or model
prediction is supplied as a dedicated dispatch feature. Text can still contain
IDs, and hashed words can collide. No external estimator dependency is needed.

For repeated label-free Tiny questions, supply matching evaluation models,
ordered questions and explicit groups. Use the same schema and checkpoints
as training. The JSON file stores the selector only.

```python
from akasha_model.routing import Router, PreparedRouter

policy = Router.load("runs/routing/router-17.json")
scorer = PreparedRouter(
    policy, {"v0": v0, "bound": bound, "latent": latent},
    questions, groups, graph=True,
)
branch, probabilities = scorer.predict(state)
```

The example returns probabilities in caller order. Keep the existing planner
and authorization gate. The selector does not execute proposals.

## Official typed decisions

For each of 17, 29 and 41, independently fit all experts for three epochs on
1,000 training dossiers and calibrate temperatures on 100. Learn the tree
on the other 100, keeping the official 400 test rows unchanged. The previous
protocol used all 200 for calibration. Official evaluation gathers GPU-computed
predictions from a local cache after choosing the arm from context alone.
It measures quality. Real single-request dispatch is timed separately below.

The tree minimizes complete error plus 0.5 times mean field error, 0.25
times Brier and costs 0/.015/.035. These are experimental trade-offs.
Depth at most three, minimum 15 calibration examples per leaf.

| Policy | Complete by seed (%) | Mean complete | Field | Brier |
|---|---|---:|---:|---:|
| V0 | 1.75 / 5.75 / 5.25 | 4.25% | 47.33% | .1862 |
| Bound | 6 / 7.5 / 11.5 | 8.33% | 56.00% | .1584 |
| Latent ×4 | 10.25 / 7.75 / 14 | 10.67% | 57.43% | .1561 |
| Routed | 7.75 / 8.25 / 12.25 | 9.42% | 55.63% | .1616 |

The gain against V0 is 5.17 points (paired 95% bootstrap 3.25 to 7.17).
Against latent it is −1.25 points (−2.75 to +0.17). Intervals resample
dossiers after averaging seeds. The official set has been reused in earlier
work. Routed field changes versus V0 are +23.47 points for observability,
+3.07 for customer service, −0.33 for invoices and +7.00 for incidents.

Across 1,200 decisions the router used V0 410 times, bound 435 and latent
355. Branch counts by seed were 161/0/239, 145/255/0 and 104/180/116.
The policy is sensitive to training variation. Using 100 routing examples
does not establish a stable allocation.

## Single-request GPU stress test

Reuse the previous V0 and bound checkpoints. Train the four-round expert
on the same 128 synthetic cases with half of its augmented views containing
random prose. Learn the tree on 512 separate dossiers with six views each
(IDs 10000–10511). Costs include tuple error, five times false-ready,
0.25 times field error and prices 0/.025/.065. Depth at most five,
minimum 40 views per leaf. Separately fit the optional 95% confidence
coverage cutoff on IDs 11000–11127. All variants of the same dossier
stay within one partition.

Test IDs 12000–12511, three seeds, 1,536 decisions per condition. A valid
tuple permits equivalent actions. Results before abstention use canonical
Choice order. A false ready is a proposal marked ready with an incorrect
action or argument. These are repeated facts in a small synthetic grammar.

| Complete exact | V0 | Bound | Latent ×4 | Routed | Routed false ready / ready |
|---|---:|---:|---:|---:|---:|
| Clean | 53.06% | 100% | 98.05% | 99.67% | 1/517 |
| New ID | 54.95% | 99.74% | 98.24% | 99.15% | 1/508 |
| Metadata | 7.36% | 99.93% | 80.08% | 99.93% | 0/547 |
| Action metadata | 7.68% | 100% | 86.78% | 100% | 0/560 |
| Quoted note | 43.29% | 100% | 96.94% | 100% | 0/559 |
| Prose before facts | 12.50% | 85.87% | 65.95% | 84.44% | 1/482 |
| Prose after facts | 41.02% | 52.41% | 59.18% | 54.49% | 218/490 |
| Metadata and prose | 10.61% | 74.48% | 60.61% | 70.96% | 111/350 |

V0 had 68/194 false ready on appended prose and 95/95 on mixed inputs.
Both absolute error gates fail. For appended prose the routed count by
seed is 70/128/20. The optional confidence cutoff retains 1,408 cases,
786 correct, with 208 errors among 469 ready. On mixed inputs it retains
1,378 cases with 110 errors among 347 ready. Confidence does not fix this.

The selector sent 127/12,288 requests to V0, 11,634 to bound and 527
to latent across all eight conditions. Results largely track bound.
Clean Brier improved from .1558 to .0018. All 612 permission flips were
correct. Comparing unsorted menus with permuted and remapped Choice
options gave 0 winner changes for routing versus 151 for V0.

### Latency

RTX 4080 SUPER utilization samples ranged from 88% to 97%. Compare within
this run only. Times are means of per-seed percentiles in milliseconds,
32 warmups then 512 alternating requests per seed. Includes CPU dispatch,
packing, CUDA graph replay, readback and gate. Excludes startup, fitting,
optional abstention and rendering. The mixed latency run cycles through
all eight conditions equally.

| Policy | Clean median | Clean p95 | Mix median | Mix p95 |
|---|---:|---:|---:|---:|
| V0 | 1.259 | 1.678 | 1.132 | 1.633 |
| Bound | 1.416 | 1.823 | 1.292 | 1.824 |
| Latent ×4 | 2.736 | 3.403 | 2.566 | 3.399 |
| Routed | 1.431 | 2.186 | 1.271 | 2.169 |

Routing passes the twice-V0 latency criterion and reduces mixed p95 by
36% against always refining. The bound expert alone is faster at p95.

## Independent Sudoku routing

Train on the original 32 puzzles. A separate tree sees 292 ambiguous states
along correct paths on 128 other boards (3000–3127). It uses blank and
peer counts, candidate count, cell coordinates and digit frequency ranges.
It minimizes wrong first moves with costs 0/.01/.015/.05. At test time
the solution is hidden. The same minimum-candidate search orders legal
digits using one selected scorer per branch. The recurrent Sudoku scorer
uses the previous cell-digit architecture and shared weights at one or
four rounds. Text routing and Sudoku do not share checkpoints.

Test on 64 new boards (4000–4063). All methods solve 64/64 with search.
The ascending control solves 22 without search and needs 3,241 backtracks.
Time includes greedy and search evaluation over all boards. Values average
three seeds, each timed by the median of three runs.

| Ranker | Greedy solves /64 | Backtracks | Time ms |
|---|---:|---:|---:|
| V0 | 23.67 | 2755 | 784 |
| Bound | 24.33 | 2940 | 946 |
| One round | 29.67 | 3016 | 922 |
| Four rounds | 40.33 | 1472 | 759 |
| Learned routing | 39.67 | 1805 | 829 |

The tree selected four rounds 1,322 times and one round 44 times across
greedy and search runs, counting one repetition per seed. Neither text
ranker was selected. Four fixed rounds performed best on this cohort.
