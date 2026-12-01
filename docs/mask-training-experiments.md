# MASK training and CPU encoder experiments

## Data and reproduction

The paired MASK experiment uses the official `LocalLLaMA/typed-decisions`
training and test files. From the 1,200 official training states, the first 12
hex digits of the canonical context SHA-256 modulo 10 assign bucket 0 to model
selection (128 states), bucket 1 to calibration (120), and the rest to training
(952). The 400 official test states remain intact. Train, selection, calibration
and test have disjoint context hashes. The earlier soft-target ablation fixed
type balancing on all four arms, so it could not estimate the effect of
balancing. The earlier Akasha OS v4 `C`/`I` reports showed 15.9% → 48.2%
Choice, 76.0% → 88.9% Score, and 90.0% → 86.7% Noul. Those single-run
results lacked seed dispersion and context controls. The `F` arm also changed
the policy weight.

```sh
python scripts/compare_mask_training.py ablation --data-dir data/typed_decisions \
  --output runs/mask-ablation --device cuda --batch-size 12 --epochs 2
python scripts/compare_mask_training.py ablation --data-dir data/typed_decisions \
  --output runs/mask-ablation-noul --device cuda --batch-size 12 --epochs 2 --noul-repeat 3
```

Both comparisons use Tiny MASK (width 32, one encoder layer, one head layer),
four option-order views per question, the supplied soft targets, and seeds 7,
17 and 27. Within each seed, all arms start with the same weights and see the
same rows and permutations. Validation loss under each arm's objective selects
the checkpoint. The input
budgets are 512 total, 280 for the schema, and up to 72 tokens per option.
Test controls preserve each question and its label while rotating the contexts
through a seeded derangement or replacing the context with an empty JSON array.
Accuracy here uses the supplied discrete label. Score MAE uses the expected
ordinal level against the expected level of the soft target. ECE uses maximum
option probability with 15 bins. Measurements used PyTorch 2.11.0+cu128 on an
RTX 4080 SUPER. JSON reports, training data copies and weights stay in `runs/`.

## Ordinal score and description pooling

`MaskCollator` emits the canonical index of each displayed option. The ranked
probability score scatters both distributions and the option mask back to
canonical level order before computing cumulative sums. Each GRPO group still
encodes its option permutations. The log and spherical terms retain displayed
order. Only the ranked term uses the restored order, for score questions.

| Arm, original test | Choice accuracy | Score accuracy | Score MAE | Noul accuracy |
|---|---:|---:|---:|---:|
| Displayed ordinal order, uniform | 35.1% | 36.6% | 0.636 | 63.3% |
| Canonical ordinal order, uniform | 35.2% | 36.3% | 0.632 | 63.2% |
| Canonical ordinal order, balanced | 35.2% | 36.2% | 0.639 | 63.3% |
| Canonical order, marker + span mean | 41.5% | 36.2% | 0.627 | 60.1% |

The ordinal fix reduced mean Score MAE by 0.0036 and reduced exact accuracy by
0.25 percentage point in this small run. Exact correctness and the ranked
score answer different questions. Regression tests establish permutation
invariance and the higher penalty for a more distant ordinal error.

`--option-pooling marker_span_mean` averages from each `[MASK]` marker through
the retained option text, with an exclusive end before the next marker or
separator. Padding, question instructions and state sit outside the span. The
spans follow display order and use the same truncation budget as `marker`.
`marker` remains the default and is loaded for older checkpoints. Losing any
option marker produces an explicit encoding error.

| Test type and cardinality | Questions with state truncated | Questions with options truncated | State tokens kept | Option tokens kept |
|---|---:|---:|---:|---:|
| Choice 3–5 | 598 / 600 | 500 / 600 | 137,480 / 400,315 | 145,400 / 168,700 |
| Score 3–5 | 798 / 800 | 200 / 800 | 183,075 / 540,712 | 175,700 / 180,100 |
| Noul 2 | 537 / 600 | 100 / 600 | 195,464 / 410,753 | 58,800 / 59,100 |

On 400 Choice questions with an option longer than 72 bytes, the marker arm
scored 40.2% and span pooling scored 48.7%. Those figures also held with the
context removed. Across all Choice questions the paired gain was 6.3 ± 4.7
points (mean ± sample SD across seeds). Noul lost 3.2 ± 6.5 points and its Brier
score increased from 0.145 to 0.166. The boosted Choice score persists when
the context is shuffled (41.4%) or removed (41.4%), so this experiment does not
establish better use of context. Keep marker pooling as the reference.
The warmed whole test pass with four permutations per question took 4.14 s
for marker and 4.58 s for span pooling (mean across three runs, including
collation and reports), at about 2,018 MiB peak allocated CUDA memory for both.
The JSON report also records per-type permutation flip rate and JS divergence.

## Loss balancing with a Noul majority

`--noul-repeat 3` repeats each Noul question three times in the training split
while preserving the two untouched holdouts and the official test. Both arms
process the same 1,427 Choice, 1,904 Score and 4,287 Noul questions (56.3% Noul)
per epoch. This is a controlled frequency perturbation on typed-decisions.
Akasha OS v4 has a different mix (nine Noul for every Choice and Score).

| Type | Uniform accuracy | Balanced accuracy | Paired accuracy change | Brier uniform → balanced | ECE uniform → balanced |
|---|---:|---:|---:|---:|---:|
| Choice | 38.9% | 35.2% | −3.67 ± 2.57 points | 0.271 → 0.263 | 0.121 → 0.091 |
| Score | 36.5% | 36.2% | −0.29 ± 0.40 points | 0.204 → 0.201 | 0.064 → 0.053 |
| Noul | 63.4% | 63.5% | +0.06 ± 1.75 points | 0.142 → 0.144 | 0.041 → 0.048 |

Score MAE moved from 0.647 to 0.640. With shuffled or absent context, balanced
Choice remained at 35.2% and Score at 36.2%. Balanced Noul went from 63.5%
to 63.2% with shuffled context and 62.9% with absent context. Uniform choice
varied between 38.7% and 38.9% across the controls. Dispersion is paired sample
SD across three seeds. The lower Choice and Score ECE comes with a loss of
Choice accuracy, and the controls show limited state reliance. Keep uniform
averaging as the default. The results concern this short training budget and
the measured type mix.

## Audited temperature fitting

```sh
akasha-mask-calibrate runs/mask-ablation/7-canonical_uniform.pt \
  runs/mask-ablation/data/calibration.jsonl --train runs/mask-ablation/data/training.jsonl \
  --validation runs/mask-ablation/data/validation.jsonl --test data/typed_decisions/test.jsonl \
  --output runs/mask-calibrated-seed7.pt --report runs/mask-calibrated-seed7.json
```

The audited mode rejects context overlap and records file hashes. It fits one
positive temperature per type by minimising hard-label NLL on calibration
data. The report evaluates soft-target NLL and Brier, label ECE, and
confidence-threshold coverage/error curves on the separate test set, by type
and cardinality bucket. The checkpoint stores the same temperatures in the
configuration and model state. Evaluation scales valid logits after scoring.
Training starts or resumes with unit temperatures, and its selection loss is
uncalibrated. Older checkpoints without temperatures load at T=1.

| Type | Fitted T | Test NLL before → after | Brier before → after | ECE before → after |
|---|---:|---:|---:|---:|
| Choice | 0.369 | 1.408 → 1.438 | 0.261 → 0.272 | 0.122 → 0.102 |
| Score | 0.383 | 1.350 → 1.320 | 0.201 → 0.192 | 0.045 → 0.067 |
| Noul | 0.602 | 0.632 → 0.631 | 0.144 → 0.143 | 0.051 → 0.035 |

All 2,000 test decisions retained their predicted labels. Choice's soft NLL
and Brier and Score's ECE worsened, so this single-seed check supports the
audited workflow and gives mixed evidence for deploying these temperatures.
The test only covered one cardinality bucket per type and offers no basis for
fitting per-cardinality temperatures or changing gate thresholds.

## Activation memory

```sh
HF_HUB_OFFLINE=1 python scripts/compare_mask_training.py profile \
  --data-dir data/typed_decisions --output runs/mask-profile --device cuda --encoder hf \
  --batch-size 1 --head-max-len 384 --option-max-len 48
```

BERT base uncased with one MASK head layer, FP32, RTX 4080 SUPER, CUDA 12.8,
PyTorch 2.11.0+cu128, seed 7. After three warm-up updates, twelve consecutive
training updates used five questions per state, four views per question and
149–224 tokens per view (193 mean), within BERT's 512 positions. Timings cover
forward, loss, backward and optimizer, excluding collation and host-to-device
transfer. VRAM is peak PyTorch allocation and excludes driver allocations.

| Mode | Peak allocated VRAM | Mean update | Questions/s | States/s | Held-out label accuracy |
|---|---:|---:|---:|---:|---:|
| Reference | 4,429 MiB | 142 ms | 35.2 | 7.03 | 34.05% |
| Activation checkpointing | 2,292 MiB | 181 ms | 27.6 | 5.52 | 34.05% |

Peak allocation fell 48%, with updates taking 27% longer. The first update's
logits, loss and gradient norm matched within PyTorch tolerances. The maximum
per-type Brier change on the held-out check was below 0.00001. The comparison
was a short profile with finite losses and gradients. The opt-in
`--activation-checkpointing` keeps every question and every permutation and
recomputes transformer activations during backward. Standard FP32 is used on
CPU, CUDA and MPS without automatic mixed precision. The default keeps normal
activation storage. Unsupported backbones produce an explicit error when
checkpointing is requested. CPU gradients and CUDA training were verified.

## CPU byte n-grams

```sh
python scripts/compare_ngram_encoder.py --data-dir data/typed_decisions --output runs/ngram-cpu
```

The experiment changes only the state encoder of `MultiQuestionTinyScorer`.
It uses the same question encoding, typed heads and configuration across
arms. The reference averages UTF-8 bytes with learned position embeddings.
The experimental encoder hashes contiguous 1–4 byte windows into an
`EmbeddingBag` with a fixed base of 1,000,003 and a seed derived from the
window length. Hashes are stable across runs and systems. ID zero represents
padding and is excluded from the bag's mean. Inputs use the existing UTF-8
byte serializer. Clipping is by byte count and may end on part of a multibyte
character. Hashing reads bytes directly. There is no Hub dependency.

Both encoders see either 384 or 1,536 context bytes with question and option
caps of 512 and 384. The models each have 78,945 parameters. A 1,536-row state
table keeps capacity fixed in every arm, with shared layers identically
initialised within each seed. The three seeds train for three epochs with
batch 16. The experiment uses the same official train/test files as above,
with bucket 0 for checkpoint selection and all other official training
states used for training. Comparison at equal input length measures the
architecture effect. Comparison across lengths within a model measures the
effect of context coverage.

The report includes accuracy by type on complete, shuffled and removed
contexts, plus subsets identified by tool-related instructions or agent traces, path patterns,
JSON states, and repeated question schemas for which the held-out labels
differ across contexts. Subsets may overlap. The repeated-schema test probes
whether the answer changes with the state under a fixed question.

| First CPU comparison | Choice accuracy | Score accuracy | Noul accuracy | Forward p50 / p95 | Sampled process RSS |
|---|---:|---:|---:|---:|---:|
| Byte, 384 bytes | 40.89% | 36.17% | 63.22% | 5.77 / 18.08 ms | 709 MiB |
| Byte, 1,536 bytes | 41.17% | 36.13% | 63.22% | 8.55 / 32.88 ms | 714 MiB |
| N-gram, 384 bytes | 41.56% | 33.54% | 64.33% | 8.99 / 19.27 ms | 715 MiB |
| N-gram, 1,536 bytes | 41.17% | 33.96% | 63.72% | 12.34 / 36.02 ms | 715 MiB |

This first comparison used three seeds, two CPU threads on a Ryzen 7 9800X3D,
PyTorch 2.11.0+cu128 running on CPU, and 40 timed forwards per seed after
warm-up. Each sample is a pre-encoded batch of 16 states. The short batches
padded to 384 bytes. Long batches padded to 417–1,536 bytes. The table gives
the mean of each seed's percentiles and sampled process RSS maxima. This RSS
includes the evaluator and allocator state across arms in the same process.
The first run also used a different draw for the shared layers in the short
n-gram arm. The current runner matches those initial weights and adds the
repeated-schema subset to the controls.

At 1,536 bytes, removing the state changed Noul accuracy from 63.2% to 54.0%
for the byte encoder and from 63.7% to 49.7% for n-grams. On the first path
subset (13 states), Score accuracy was 41.0% for byte and 34.6% for n-grams.
The first JSON and tool-pattern selectors both reached all 400 states. The
current runner restricts tool-related instructions at question level. Keep
the byte encoder as the CPU default. The longer n-gram arm cost additional
time and provided comparable Choice, lower Score, and a small Noul gain on
the full original test. The prototype measures supervised byte multitask
inference and stays outside the MASK/RLCD entry points.
