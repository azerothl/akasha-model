---
title: Checkpoint formats and calibration
description: Local checkpoint loading, compatible architectures and calibration entry points.
sidebar_position: 30
tags: checkpoints, calibration
---

# Checkpoint formats and calibration

`akasha_model.checkpoints.load_any_checkpoint` recognizes the MASK, single-choice and byte-multitask families. New checkpoints include a format version and architecture/capability metadata. Supported older checkpoints are identified from their fields. An unknown layout is rejected.

| Checkpoint family | Use |
|---|---|
| MASK | Typed decisions with a tiny, BERT or compatible encoder. Supports per-type temperature calibration. |
| Byte multitask | Local typed decisions with independent Choice, Score and Noul heads and optional prepared state. |
| Single-choice | Legacy Choice-only models used by `akasha-predict` and the ensemble examples. |

PyTorch loaders use weights-only deserialization by default. Some legacy loaders expose a trusted-file override for old full-pickle checkpoints. Release wheels contain code and entry points. Use a checkout for the shipped demo checkpoints and training scripts.

## Calibrating on held-out data

- `akasha-mask-calibrate` fits temperatures by question type. The saved checkpoint's metadata and model buffer agree, and the temperatures apply at inference.
- `akasha-multitask-calibrate` calibrates byte multitask outputs.
- `akasha-calibrate` covers the single-choice path.

The ordinal Score loss now maps permuted displays back to canonical level order before computing distance. RLCD training retains its permutation groups. Use isolated calibration, test and out-of-distribution families when evaluating a policy or changing thresholds.

The evaluated BERT MASK mix candidate can load from local `.pt` weights with a locally cached encoder. Its numeric sensitivity was tested on synthetic Option A sessions. The released gate demo checkpoint serves tool-gate examples.

- [Checkpoint metadata and loader](https://github.com/azerothl/akasha-model/blob/main/docs/checkpoints.md)
- [MASK training and calibration experiments](https://github.com/azerothl/akasha-model/blob/main/docs/mask-training-experiments.md)
- [Offline Path B and mix checkpoint results](https://github.com/azerothl/akasha-model/blob/main/docs/path-b-offline.md)
