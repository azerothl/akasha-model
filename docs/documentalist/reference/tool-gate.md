---
title: Tool authorization and host contracts
description: Deterministic authorization, optional model signals and the host execution boundary.
sidebar_position: 20
tags: tool-gate, contracts
---

# Tool authorization and host contracts

Path A evaluates a proposed tool call using the host's catalog, arguments and signals. It is installed with the base Python package, and a Rust implementation is available in the checkout. Path B can score authorization, risk and context using local weights. The host applies its policy before dispatch.

| Plan status | Host behavior |
|---|---|
| `ready` | Recheck the authorized proposal and dispatch through the host when appropriate. |
| `abstain` | Request clarification, confirmation or review as indicated by the reason and authority profile. |
| `blocked` | Stop the proposal for the recorded reason. |

The host can apply catalog allowlists, placement policies, invocation budgets and authority profiles. The Python and Rust bridge documents versioned request and result shapes, outcome records and audit envelopes. Authorization gates and optional evidence references serve distinct purposes. Model scores can support additional abstention after an authoritative `ready`.

The model replay accepts independent calibration and test cohorts and preserves the Path A veto. Establish acceptance thresholds with representative held-out traces. The current experimental coverage figures do not set a production threshold.

For audio mixing, the shared contracts cover host-computed descriptors, preset choices, and confirmable before-and-after proposals. Synthetic Option A tests measure agreement with documented rules. Option B adds a schema and importer for human labels.

- [Tool gate guide](https://github.com/azerothl/akasha-model/blob/main/docs/using-the-tool-gate.md)
- [Rust gate and FFI](https://github.com/azerothl/akasha-model/blob/main/docs/rust-gate.md)
- [Wire and mix contracts](https://github.com/azerothl/akasha-model/blob/main/docs/contracts/README.md)
- [Threshold validation issue](https://github.com/azerothl/akasha-model/issues/104)
