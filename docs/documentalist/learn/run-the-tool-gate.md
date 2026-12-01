---
title: Run the tool gate in Python
description: Install the base package and authorize a sample proposal with explicit host signals.
sidebar_position: 10
tags: installation, tool-gate
---

# Run the tool gate in Python

Install the base package in a Python 3.10 or later environment.

```sh
python -m pip install 'akasha-model==0.4.0'
```

Save this example as `gate_example.py` and run `python gate_example.py`.

```python
from akasha_model import GateSignals, ToolProposal, ToolSpec, evaluate_gate

tools = {
    "notes.read": ToolSpec("notes.read", required_capability="notes"),
    "notes.list": ToolSpec("notes.list", required_capability="notes"),
}
proposal = ToolProposal("notes.read", {"name": "notes.txt"})
plan = evaluate_gate(
    tools,
    proposal,
    GateSignals(authorized=1.0, sufficient_context=1.0, capability_present=1.0),
)
print(plan.status, plan.reason)
```

This prints a `ready` plan. Set `authorized=0.0` to see the explicit denial. The demo only evaluates the proposal. Real applications supply authoritative grant and context signals and own dispatch.

- [Path A, Path B and host policies](https://github.com/azerothl/akasha-model/blob/main/docs/documentalist/reference/tool-gate.md)
