---
title: Passage ranking and interface captures
description: Optional local reranking and typed decisions on static interface images.
sidebar_position: 40
tags: retrieval, vision
---

# Passage ranking and interface captures

## Local passage ranking

Install the `transformers` extra to use a cross-encoder. `LocalReranker` takes a query and a short list of `Passage(id, text)` values. It returns IDs, ranks and scores. The defaults are 32 candidates and a 512-token pair budget. Ties retain input order.

With no checkpoint, the reranker returns the first-stage order with null scores. An explicit local safetensors checkpoint activates the cross-encoder. `fallback_to_input=True` allows input-order fallback if that checkpoint is absent. On the Akasha documentation evaluation, BM25 had higher nDCG@10 than the tested cross-encoder.

## Static interface captures

Install the `captures` extra and train the included demo profile. `CaptureScorer` expects one static PNG or JPEG. The minimum size is 32 × 24, with limits of 4,194,304 pixels and 16 MiB. The profile recognizes `active_section` as Choice over `overview`, `activity` and `settings`, and `confirmation_dialog` as Noul.

The profile was evaluated on original synthetic interfaces. Use the separate screen-control examples for the Doom and chess controller models. Those examples share a 12-row controller table with Doom on rows 0–6 and chess on rows 7–11.

- [Reranking and capture exercises](https://github.com/azerothl/akasha-model/blob/main/docs/documentalist/learn/try-optional-features.md)
- [Reranker baseline training and comparisons](https://github.com/azerothl/akasha-model/blob/main/docs/typed-decision-pilots.md#public-cranfield-evaluation)
- [Game examples](https://github.com/azerothl/akasha-model/blob/main/docs/games-cuda-stockfish.md)
