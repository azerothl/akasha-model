---
title: Typed decision API and CLI
description: Request shapes, response fields, evidence and prepared state for local inference.
sidebar_position: 10
tags: api, jsonl
---

# Typed decision API and CLI

`DecisionScorer` accepts local byte multitask and MASK checkpoints. A MASK checkpoint backed by a Hugging Face model also needs its encoder and tokenizer available locally. Install the `torch` extra for tiny MASK and byte models or the `transformers` extra for a Hugging Face encoder.

## Requests and responses

The CLI accepts one object per line with `context` and `questions`. Context can be text, a JSON object or a JSON array. Question IDs are unique within each request. Inference requires no training labels. Python callers construct the same request with `DecisionRequest` and the typed question classes, then call `DecisionScorer.predict` or `predict_many`.

| Question | Additional request fields | Response |
|---|---|---|
| `choice` | `options` with 2 to 255 unique names. An option can include `description`, `not_for` and `examples`. | Probabilities keyed by option name, the winning name as `value`, and `confidence`. |
| `score` | `levels` with 2 to 10 ordered descriptions, subject to the checkpoint's limits. | `levels`, probabilities keyed by stringified level index, the expected index as `value`, and `confidence`. |
| `noul` | Optional `criteria` with `true` and `false` descriptions. | Probabilities keyed by `false` and `true`, and a Boolean `value`. |

Every question supplies `id`, `type` and `instructions`. Answers keep the caller's question order. Canonical Choice changes evaluation order to a stable name order and restores caller order in the response. Ties use the canonical name order when enabled. Score levels always retain their ordinal meanings.

For explicit uncertainty, set `no_candidate` or `insufficient_context` to an actual option name. Designating either adds a `status` of `selected`, `no_candidate` or `insufficient_context`. The latter two produce a null `value` and keep the selected option's probability.

## Command options

| Option | Behavior |
|---|---|
| `--checkpoint PATH` | Required local weights. |
| `--input FILE` | UTF-8 input file. Omit it to read standard input. |
| `--batch-size N` | Number of lines handled together, from 1 to 128. Default 8. |
| `--device DEVICE` | Defaults to `cpu`. Use `auto`, `cuda` or `mps` where available. |
| `--canonical-choice` | Enables stable Choice input ordering. |

Each nonblank line yields its one-based `line` number and either `answers` or an `error` message. Checkpoint loading errors are reported at startup.

## Evidence and prepared state

Optional `evidence_rules` associate a `question_id` and an `answer` with `sentences` or named JSON `fields`. Use an option name for Choice, a stringified winning index for Score, or `true` or `false` for Noul. The scorer verifies matches against the original input. Text offsets are half-open Unicode code-point offsets. Structured references use RFC 6901 JSON pointers. Python callers can use `allow_evidence` to filter references before returning them. Evidence locates known text or fields. Evaluate whether the reference supports the decision in the host.

Byte checkpoints can opt into a per-scorer cache of encoded tensors by setting `cache_bytes`. Call `prepare_state(state)` and pass the handle as `prepared` to `predict`. The handle is valid for the original state and scorer until eviction or a cache clear. `cached_tensor_bytes` reports the number of retained tensor bytes. MASK evaluates the state and question jointly.

- [Worked JSONL and Python examples](https://github.com/azerothl/akasha-model/blob/main/docs/documentalist/learn/score-local-requests.md)
- [Full inference guide](https://github.com/azerothl/akasha-model/blob/main/docs/typed-decision-api.md)
