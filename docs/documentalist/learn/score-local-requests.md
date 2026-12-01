---
title: Score local JSONL and Python requests
description: Run akasha-decide with a demo checkpoint and reuse a prepared byte state in Python.
sidebar_position: 20
tags: jsonl, inference
---

# Score local JSONL and Python requests

Install the package with PyTorch and get the demo byte checkpoint from the matching GitHub tag.

```sh
python -m pip install 'akasha-model[torch]==0.4.0'
git clone --branch v0.4.0 --depth 1 https://github.com/azerothl/akasha-model.git
cd akasha-model
```

Save this single line as `requests.jsonl`.

```json
{"context":{"request":"Read notes.txt","target":"notes.txt"},"questions":[{"id":"route","type":"choice","instructions":"Which action fits?","options":["notes.read","notes.list","unknown","missing"],"no_candidate":"unknown","insufficient_context":"missing"},{"id":"risk","type":"score","instructions":"Rate the risk.","levels":["low","medium","high"]},{"id":"target","type":"noul","instructions":"Is a target named?"}],"evidence_rules":[{"question_id":"target","answer":"true","fields":{"target":"notes.txt"}}]}
```

```sh
akasha-decide --checkpoint examples/gate/checkpoints/gate-tiny.pt --input requests.jsonl --canonical-choice
```

Look for the three question IDs in `answers`. The output contains distributions for each question. If the checkpoint selects true for `target`, the evidence rule can return the verified pointer `/target`. This preset is a demo checkpoint. The example exercises the request and response contract.

## Reuse the same context

Use the prepared-state interface when several requests share the same byte-encoded context.

```python
import json
from pathlib import Path

from akasha_model.inference import DecisionScorer, decision_request_from_dict

request_line = Path("requests.jsonl").read_text(encoding="utf-8").splitlines()[0]
request = decision_request_from_dict(json.loads(request_line))
scorer = DecisionScorer(
    "examples/gate/checkpoints/gate-tiny.pt",
    canonical_choice=True,
    cache_bytes=262144,
)
prepared = scorer.prepare_state(request.state)
answers = scorer.predict(request, prepared=prepared)
print(answers["target"])
```

- [Typed request fields and CLI options](https://github.com/azerothl/akasha-model/blob/main/docs/documentalist/reference/typed-decisions.md)
- [Applying model signals in a host](https://github.com/azerothl/akasha-model/blob/main/examples/typed_decisions/gate_read.py)
