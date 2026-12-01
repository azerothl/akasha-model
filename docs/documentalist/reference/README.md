---
title: Akasha Model
description: Typed inference, tool gating, checkpoints and measurements for Akasha Model.
sidebar_position: 0
---

# Akasha Model

Akasha Model scores a changing set of typed options. `Choice` returns a distribution over named alternatives, `Score` over ordered levels, and `Noul` over false and true. A Choice menu can include explicit options for missing context or no suitable candidate.

Version **0.4.0** adds local Python and JSONL inference, verified evidence, reusable state for byte checkpoints, optional cross-encoder ranking and decisions on static interface captures. The deterministic tool gate remains usable in a Python environment without PyTorch. The application owns tool execution.

## Reference pages

- [Typed decision API and CLI](https://github.com/azerothl/akasha-model/blob/main/docs/documentalist/reference/typed-decisions.md)
- [Tool authorization and host contracts](https://github.com/azerothl/akasha-model/blob/main/docs/documentalist/reference/tool-gate.md)
- [Checkpoint formats and calibration](https://github.com/azerothl/akasha-model/blob/main/docs/documentalist/reference/checkpoints.md)
- [Passage ranking and interface captures](https://github.com/azerothl/akasha-model/blob/main/docs/documentalist/reference/ranking-and-captures.md)
- [Evaluation results and limits](https://github.com/azerothl/akasha-model/blob/main/docs/documentalist/reference/evaluations.md)

## Related documentation

- [Learn](https://github.com/azerothl/akasha-model/blob/main/docs/documentalist/learn/README.md)
- [Release notes](https://github.com/azerothl/akasha-model/releases/tag/v0.4.0)
- [Repository and installation](https://github.com/azerothl/akasha-model/blob/main/README.md)
