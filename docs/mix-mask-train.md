# Mix MASK training recipe (issue #82 / T8)

T4 ([#59](https://github.com/azerothl/akasha-model/issues/59)) measured tiny and
BERT MASK checkpoints trained on raw mix JSON: they matched the **majority
prior** on every control. That is **not** a publishable mix MASK.

`examples/gate/checkpoints/gate-tiny.pt` is a **tool-gate** demo (byte
multitask). It is **not** a mix checkpoint. Do not evaluate it as T8.

## What this recipe changes

Schema-first MASK puts options before state. Compact JSON descriptors are still
hundreds of bytes; the tiny **byte** tokenizer then clips dB/LUFS. Training
with `--mix-compact-state` renders `mix-compact-v1` text (rms/lufs/masking
first). Host contracts stay on schema v1 JSON; compact text is a MASK encoding
only, stored on the checkpoint as `config.mix_compact_state`.

Weights stay in `runs/` (gitignored). Do not commit private mix `.pt` files.

## CPU (tiny encoder)

```sh
python scripts/generate_mix_dataset.py --output data/mix_synth --rows 240
python scripts/audit_mix_dataset.py --input data/mix_synth
python scripts/train_mix_mask.py --data data/mix_synth --device cpu \
  --output runs/mix-mask-tiny.pt --rows 240 --epochs 20
```

`train_mix_mask.py` calls RLCD with `--mix-compact-state --mask-layout state_first`
`--type-balance --target-mode one_hot --group-size 1`, then T4
(`scripts/evaluate_mix_number_sensitivity.py`). Exit 0 only if the T4 judge
(`majority_sensitivity_verdict`) sees ≥0.08 accuracy over majority **and** a
≥0.08 drop on `numbers_removed` or `numbers_perturbed` on that head.

A CPU probe (120 Option A rows, 8 tiny epochs) stayed within one example of the
majority prior on baseline. A subsequent tiny CUDA trial (1,200 rows, 20 epochs,
batch 12, seed 7) exceeded the prior by 1.7 / 4.0 / 2.9 percentage points on
choice / score / noul, below the 8-point requirement.

## Validated T8 BERT recipe

Generate Option A with the default generator seed and audit the splits before
training. Cache `bert-base-uncased` locally before enabling offline Hub mode.

```sh
python scripts/generate_mix_dataset.py --output data/mix_t8 --rows 1200
python scripts/audit_mix_dataset.py --input data/mix_t8
HF_HUB_OFFLINE=1 python -m akasha_model.rlcd data/mix_t8/train.jsonl \
  --validation data/mix_t8/validation.jsonl --output runs/mix-mask-bert-t8-1200-seed7.pt \
  --encoder hf --hf-model bert-base-uncased --max-len 256 --head-max-len 144 \
  --option-max-len 24 --head-layers 1 --group-size 1 --batch-size 12 --epochs 6 \
  --device cuda --seed 7 --mix-compact-state --mask-layout state_first \
  --type-balance --target-mode one_hot --encoder-learning-rate 5e-5
python scripts/evaluate_mix_number_sensitivity.py --data data/mix_t8 --device cuda \
  --offline-hub --encoders rule_prior,majority_prior,mask:runs/mix-mask-bert-t8-1200-seed7.pt \
  --output runs/mix-t8-bert.json
```

Run the T8 judge on that report with `majority_sensitivity_verdict` from
`akasha_model.mix`. The measured run used PyTorch 2.11.0+cu128 on an RTX 4080
SUPER and 833 training, 193 validation and 174 held-out test sessions. The
checkpoint was selected on validation loss. Each row has one question of each type.

| Head | Majority accuracy | Original accuracy | Numbers removed | Numbers perturbed |
|---|---:|---:|---:|---:|
| Choice | 50.6% | 75.9% | 29.3% | 66.7% |
| Score | 52.9% | 92.5% | 22.4% | 75.3% |
| Noul | 46.6% | 100.0% | 53.4% | 86.8% |

All three heads passed the existing T8 judge. This is a one-seed measurement
of agreement with the synthetic Option A rules. Human annotation and listening
quality remain separate validation targets under [#83](https://github.com/azerothl/akasha-model/issues/83).
The measured weight file stays outside Git. Its SHA-256 is
`d5c9490dddf5585ca17ca745555d2083dc8e0d2d0737de702b08e609b9b14bf`.
See [weight provenance](licences-poids.md) before redistribution.

## ONNX / GGUF

T10 ([#84](https://github.com/azerothl/akasha-model/issues/84)) retains local
`.pt` for this BERT checkpoint. The decision and offline loading check are
documented in [Path B offline](path-b-offline.md).
