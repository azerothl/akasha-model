---
title: Try passage ranking and interface captures
description: Compare a local reranker with retrieval order and run the synthetic screenshot lab.
sidebar_position: 30
tags: reranking, vision
---

# Try passage ranking and interface captures

## Compare passage order

Start by returning the first-stage order. When a compatible local cross-encoder is available, pass its directory to `LocalReranker` and compare against that baseline. This path requires the `transformers` extra.

```python
from akasha_model.rerank import LocalReranker, Passage

query = "How do I load local weights?"
passages = [
    Passage("offline", "Load a local checkpoint from the application directory."),
    Passage("evaluation", "Use held-out families to evaluate a checkpoint."),
]
baseline = LocalReranker().rank(query, passages)
reranker = LocalReranker("runs/cranfield/cross-encoder", fallback_to_input=True)
print(baseline)
print(reranker.rank(query, passages))
```

Use the [Cranfield recipe](https://github.com/azerothl/akasha-model/blob/main/docs/typed-decision-pilots.md#public-cranfield-evaluation) to build the optional reference checkpoint. Benchmark the two orders on the queries and corpus your application actually serves.

## Train the capture demo

From the v0.4.0 checkout, install the capture dependencies and run the demo.

```sh
python -m pip install 'akasha-model[captures]==0.4.0'
python examples/typed_decisions/captures_demo.py --out runs/interface-captures
```

The demo generates static interfaces and scores two questions about them. Inspect the printed evaluation and use the trained `capture.pt` with `CaptureScorer` to try the generated PNGs.

- [Reranker and capture reference](https://github.com/azerothl/akasha-model/blob/main/docs/documentalist/reference/ranking-and-captures.md)
- [CaptureScorer Python example and measurements](https://github.com/azerothl/akasha-model/blob/main/docs/typed-decision-api.md#static-interface-captures)
