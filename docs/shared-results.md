# Joint routing and error estimation

**Keep V0 by default.** The TinyStories warm-up improves average official
accuracy but remains below the previous router's historical result. The
learned policy skips the deepest exit, and appended prose still exceeds
V0's absolute false-ready count. Production qualification under #104 remains
open. No external actions were executed.

## What runs

One Tiny byte encoder feeds three exits. The first uses a direct option
scorer. The second mixes a learned contextual filter with 15% of the byte
features and one linked exchange. The third adds a learned projection and
four tied updates. A shared control network predicts three routing scores
and three whole-request error probabilities before exit execution.

All exits train together with one optimizer. The decision objective averages
three GRPO losses and paired-view consistency. Routing cross-entropy has
weight .30. Its soft target uses observed tuple error plus half the field
error and costs 0/.025/.065 at temperature .12. Binary error loss has weight
.25. For the official labels, training checks the actual aligned label.
A preliminary run using positive target mass erroneously counted incorrect
soft alternatives and was discarded. Synthetic cases allow equivalent actions.
The continuous code tokenizer is fitted and frozen before joint training.

Prepared inference runs one trunk graph, reads six values to the host and
runs only the chosen exit graph. A risk cutoff can stop before that second
graph. The direct batched path scores all branches for training and offline
evaluation. Both paths give matching selected probabilities in the tests.
The shared model has 179,752 parameters versus 371,588 for the three separate
experts together and 27,425 for V0. The fast exit inherits the shared encoder
and has its own weights. It is not the frozen V0 checkpoint.

## NCM data

The [collection](https://huggingface.co/collections/hazyresearch/ncm) calls
NCM **Next-Concept Modeling**. The [pinned dataset card](https://huggingface.co/datasets/hazyresearch/ncm-datasets/blob/6580ba41a4b0a976dde876fbe84d25327617b0e6/README.md)
lists MIT at repository level. [Upstream TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
lists CDLA-Sharing-1.0. No data or trained weights are redistributed.
The Hub contains train and validation streams for TinyStories, LM1B and
OpenWebText. XSum, WMT14 and Sudoku evaluation rows were excluded from
training. Only TinyStories was used for external warm-up.

The downloader reads bounded prefixes from a pinned revision and parses
only literal containers via pickletools. The experiment uses 2,048 training
and 256 validation examples with no identical prompts across splits. Each
uses 20 preceding BPE tokens and asks for the next alphabetic BPE piece
among four candidates sampled from the same split. Validation is separate
from the Akasha task. This is a small adapted choice task, without NCM
checkpoint weights or a reproduction of full NCM training.

The NCM arm gets 64 additional updates before identical target-task fitting.
Extra compute and dataset effects cannot be separated in this comparison.

## Synthetic decision audit

Seeds 17/29/41. Each shared arm gets 160 target updates on 128 dossiers
with paired menu orders and prose or metadata augmentation. Temperatures
use the usual 64 calibration cases. The optional error threshold targets
95% retention across eight conditions on 64 other IDs (13000–13063).
Evaluate 512 new IDs (14000–14511) with eight variants per ID. The 12,288
predictions per model include repeated facts. These synthetic variants do
not represent independent production traffic. The previous selector and V0
use their existing frozen weights. Complete accuracy precedes abstention.

| Condition | V0 | Previous router | Shared | Shared + TinyStories |
|---|---:|---:|---:|---:|
| Clean | 49.28% | 99.61% | 97.40% | 99.74% |
| New ID | 53.65% | 99.67% | 98.05% | 99.74% |
| Metadata | 6.90% | 99.48% | 96.03% | 98.89% |
| Action metadata | 6.32% | 99.54% | 97.72% | 97.53% |
| Quoted note | 38.74% | 99.61% | 96.94% | 98.76% |
| Prose before facts | 11.33% | 83.27% | 96.42% | 98.31% |
| Prose after facts | 37.11% | 56.05% | 76.89% | 73.31% |
| Mixed | 9.18% | 71.16% | 95.31% | 95.18% |
| Mean | 26.56% | 88.55% | 94.34% | 95.18% |

Both shared variants made zero winner changes on 1,536 reversed menus.
They passed 609 and 621 of 624 permission transitions respectively, versus
624 for the previous selector. A ready proposal is incorrect if its action
or argument is invalid. No proposal is executed.

| Policy | Incorrect ready / ready | Error Brier | Incorrect ready after cutoff |
|---|---:|---:|---:|
| V0 | 717/1469 | .3346 | 685 |
| Previous | 349/4024 | .0944 | 348 |
| Shared | 79/4308 | .0509 | 79 |
| Shared + TinyStories | 98/4108 | .0462 | 98 |

V0 and the previous selector use one minus minimum field confidence as
an error proxy. The learned score estimates complete tuple error, not
specifically an incorrect ready proposal. On appended prose, V0 has 59
incorrect ready proposals, the previous selector 228 and the two shared
models 79 and 82. The latter predict mean risks of 1.80% and 0.97% against
23.11% and 26.69% observed tuple errors. Thresholding retains every incorrect
ready event for these models. This fails the absolute error criterion.

### Which exits help?

| Shared fit | Fast | Filter | Four rounds | Learned dispatch | Lowest predicted risk |
|---|---:|---:|---:|---:|---:|
| Without warm-up | 34.64% | 96.32% | 95.08% | 94.34% | 95.98% |
| TinyStories | 34.85% | 96.09% | 95.85% | 95.18% | 96.33% |

These offline ablations use caller order. Learned dispatch uses the fast
exit 744 and 727 times respectively, the filter for the remainder and
zero four-round exits. Choosing minimum estimated risk instead sends
25.0% and 39.6% through refinement but produces 108 and 123 incorrect ready
proposals. No variant meets the requirements for a default change.

## NCM Sudoku transfer

Only 32 locally generated boards train the scorers. Use the first 128
held-out puzzles per difficulty. Check digits, clues and reference validity.
Minimum remaining values and legal candidates are common to all arms.
Compare exact full grids with no backtracking, averaged across three seeds.

| Ranker | Easy /128 | Medium /128 | Hard /128 |
|---|---:|---:|---:|
| Ascending | 121 | 109 | 60 |
| V0 | 122.33 | 106.67 | 57.00 |
| Shared | 123.00 | 108.33 | 55.33 |
| Shared + TinyStories | 123.67 | 108.67 | 57.33 |
| Sudoku-specific four rounds | 127.33 | 119.67 | 95.00 |

Forced moves alone solve 121/100/40 grids respectively. The specialized
four-round cell and digit network is a separate architecture. No Sudoku
solution from the Hub was used for supervision.

## Reproduction and opt-in use

Use the [routing environment and controls](routing-results.md), CUDA-enabled
PyTorch, two OpenMP threads and the repository root on PYTHONPATH. The
download command requires network access. Outputs remain under runs/.

```sh
python scripts/ncm_sample.py
python scripts/continuous_fit.py
python scripts/robust_fit.py --bound
python scripts/route_fit.py
python scripts/route_audit.py
python scripts/shared_fit.py
python scripts/shared_fit.py --official data/typed_decisions
python scripts/shared_audit.py --official data/typed_decisions
python scripts/shared_audit.py
python scripts/shared_exits.py
python scripts/ncm_sudoku.py
python scripts/shared_audit.py --timing
```

The official and Sudoku fits are independent experiments. The 160-byte
checkpoints are synthetic only. Supply the same ordered label-free questions
and explicit groups as training. Never use a rejected result as a proposal.

```python
from akasha_model.shared import PreparedShared, load_shared

model = load_shared("runs/shared/shared-17.pt", "cuda")
reader = PreparedShared(model, questions, groups, graph=True)
probabilities, exit_id, estimated_error = reader.predict(state, max_risk=cutoff)
```

A rejected request returns None in the first position. Pick the threshold
on separate calibration inputs for that checkpoint. The default cutoff of
1 reports all predictions for evaluation. The optional minimize_risk flag
uses the smallest predicted error in place of the learned cost-sensitive
route. The existing planner, gate and production requirements remain in force.

## Official typed decisions

Use 1,000 training rows for three epochs, 100 held-out training rows for
temperature, 100 for the optional 95% retention cutoff and the original
400 test dossiers. No official split was reshuffled. Data and caches
remain local. The test set has informed previous experiments.

| Model | Complete by seed (%) | Mean complete | Field | Field Brier | Error Brier |
|---|---|---:|---:|---:|---:|
| V0 | 1.75 / 6 / 5.5 | 4.42% | 47.38% | .1862 | .1202 |
| Shared | 4.5 / 4.25 / 9.25 | 6.00% | 53.05% | .1710 | .0531 |
| Shared + TinyStories | 9.75 / 7.75 / 7.75 | 8.42% | 55.52% | .1613 | .0714 |

Paired 95% bootstrap intervals resample dossiers after averaging seeds.
Shared gains 1.58 points over V0 (0.25 to 3.00). With TinyStories it gains
4.00 points over V0 (2.08 to 6.00) and 2.42 over shared alone (0.92 to 3.92).
Warm-up regressed on seed 41. Without an equal-compute alternative warm-up,
the comparison does not establish a unique benefit from this corpus.
The earlier separate router reached 9.42% in its [prior run](routing-results.md)
on this test set. It was not retrained on the official data here.

The risk cutoff retained 53 correct of 1,156 accepted for V0, 71 of 1,131
for shared and 101 of 1,135 for TinyStories. The learned policies selected
fast/filter/refinement 1069/131/0 and 361/839/0 respectively. All branches
receive training gradients but the learned policy never uses the deepest
exit on these test rows.

## GPU cost

RTX 4080 SUPER, Windows, 32 warmups then 512 single requests per seed,
alternating models. Includes packing, routing, returned risk or baseline
confidence, synchronization, readback and gate. Excludes setup and optional
abstention. Mean of per-seed percentiles in ms. Measurements ran separately
from training. GPU utilization samples varied from 3% to 96%.

| Model | Clean median | Clean p95 | Mixed median | Mixed p95 |
|---|---:|---:|---:|---:|
| V0 | .622 | .868 | .534 | .889 |
| Previous separate router | .831 | 1.159 | .829 | 1.186 |
| Shared | 1.200 | 1.681 | 1.150 | 1.703 |
| Shared + TinyStories | 1.203 | 1.656 | 1.143 | 1.691 |

For the warm-up arm mixed p95 ranged from .904 to 3.159 ms, against .519
to 1.586 for V0. The mean is below twice V0. Sharing reduces the number of
resident parameters but the two graph launches and host decision have a cost.
