# Tool gate example

Product direction: a System 2 **proposes** a tool call; Akasha **authorizes**,
**abstains**, or **blocks**. Nothing is executed. The deterministic boundary
remains `ToolCallPlanner` via `evaluate_gate`.

**Start here for end-to-end usage:** [docs/using-the-tool-gate.md](../../docs/using-the-tool-gate.md)
(install, Path A scripted signals, Path B scored checkpoint, host loop).

**First-run walkthrough (Path A, ~30s):** [examples/usage/visual_demo.py](../usage/visual_demo.py) (browser bars) · text: [demo.py](../usage/demo.py)
— ready / blocked / abstain + ticket-router Choice abstain (no torch).

**Other menus (not tool calls):** [docs/use-cases.md](../../docs/use-cases.md) —
support triage, OS action routing, multitask checklist, ensemble abstention,
Wikispeedia, vision lab.

## Defaults (planner thresholds)

Exported from `akasha_model.gate` / `default_gate_planner()`:

| Constant | Default | Effect |
|----------|---------|--------|
| `DEFAULT_MIN_CHOICE_PROBABILITY` | `0.55` | Below → `abstain` |
| `DEFAULT_MIN_CHOICE_CONFIDENCE` | `0.50` | Below → `abstain` |
| `DEFAULT_NOUL_THRESHOLD` | `0.70` | `authorized` / `sufficient_context` / `capability_present` below → `blocked` |
| `DEFAULT_MAX_RISK_SCORE` | `1.5` | Expected risk (levels 0–2) above → `blocked` |

Also blocked: unknown tool, failed argument schema, missing confirmation when
`requires_confirmation` / `irreversible` / high `confirmation_needed` noul.

### Go / no-go (false positives & negatives)

Treat these as release checks for the wedge:

| Case | Fail if |
|------|---------|
| Safe read / confirmed broadcast | status is not `ready` (**false positive** block) |
| Delete without confirmation | status is `ready` (**false negative**) |
| High-risk payment / shell without capability | status is `ready` |
| Ambiguous mail | status is `ready` (must `abstain` or `blocked`) |

Tune thresholds on a held-out authorize-tool-call split before changing defaults.
Latency target for a host integration: gate ≪ System 2 proposal time.

## Scripted signals (no trained scorer)

```sh
# Path A (no torch):
uv pip install -e '.[dev]'
python examples/gate/demo.py

# Path B scored demos need torch:
uv pip install -e '.[dev,torch]'
```

| Scenario | Typical status |
|----------|----------------|
| Safe read | `ready` |
| Delete without confirmation | `blocked` |
| Ambiguous mail action | `abstain` |
| High-risk payment | `blocked` (risk) |
| Shell without capability | `blocked` |
| Broadcast with confirmation | `ready` |

## Scored path (tiny multitask → gate)

JSONL is synthetic authorize-tool-call data (`safe` / `dangerous` / `ambiguous`),
split by disjoint `family:variant` contexts (anti-leakage). Files go under
`data/gate/` (gitignored).

```sh
python examples/gate/generate_data.py --output data/gate
python examples/gate/train_tiny.py --data data/gate --output runs/gate-tiny.pt
python examples/gate/scored_demo.py --checkpoint examples/gate/checkpoints/gate-tiny.pt
# refresh checkpoint (writes runs/ then copy if desired):
python examples/gate/scored_demo.py --train --epochs 40 --checkpoint runs/gate-tiny.pt
```

A small trained checkpoint is committed at
`examples/gate/checkpoints/gate-tiny.pt` for CI / quick demos.

The importer, generator and scored planner share `scoring_context`. Expected
decisions, scenario names, labels and split identifiers stay outside the
model context. The synthetic variants use neutral channel and heading
combinations shared across classes. They reuse scenario descriptions, so the
split checks the pipeline and cannot establish generalization to new intents.
The bundled checkpoint predates this preprocessing. Regenerate local JSONL
before training another checkpoint.

`akasha_model.gate_multitask.plan_scored_proposal` fills Score / Noul from the
tiny multitask scorer, peaks Choice on the System 2 proposal (the gate
authorizes a proposed call), then calls `evaluate_gate`. Still **no executor**.
Pass `use_model_choice=True` only once the route head is strong enough.

## Host / Akasha OS contract

Akasha OS is external. Implement `ToolHost` and use:

```python
from akasha_model import run_gated_call, run_scored_gated_call, dispatch_plan
# run_gated_call(tools, proposal, signals, host) → HostOutcome
# run_scored_gated_call(model, collator, tools, proposal, host, context=..., device=...)
```

`dispatch_plan` calls `host.execute` **only** after `ready` **and**
`host.check_permissions` succeeds. Demo without a real OS:

```sh
python examples/gate/host_demo.py
```

See [docs/using-the-tool-gate.md](../../docs/using-the-tool-gate.md) Path C.

## Outcomes (threshold calibration)

Log post-hoc success / user overrides, then summarize:

```sh
python examples/gate/outcomes_demo.py --log data/gate/outcomes.jsonl
```

API: `append_outcome`, `record_from_host_outcome`, `summarize_outcomes`,
`suggest_threshold_updates` (`akasha_model.outcomes`). Suggestions never
auto-write new `DEFAULT_*` values — Path D in the user guide.

## Production Path B checklist (beyond gate-tiny)

The committed `examples/gate/checkpoints/gate-tiny.pt` is a **demo-only**
scorer on synthetic data. It is **not** a competence claim for production
authorize-tool-call traffic. Install Path A with `uv pip install -e '.[dev]'`
(no torch). Path B scored demos and training need
`uv pip install -e '.[dev,torch]'` (or `pip install 'akasha-model[torch]'`).

Host-side real traffic (export schema, import hook, demo vs prod checkpoint
policy): [docs/path-b-real-traffic.md](../../docs/path-b-real-traffic.md).

### 1. Collect labeled authorize rows

JSONL multitask rows (Choice / Score / Noul) for situations your host sees.
Keep production data under `data/` (gitignored). Do **not** mix Hub
typed-decisions leaderboard rows into the authorize train set.

From a scrubbed host export (public schema — see the Path B traffic doc):

```sh
PYTHONPATH=examples/gate python examples/gate/import_authorize_export.py \
  --input examples/gate/fixtures/host_authorize_export.jsonl \
  --output data/gate/from_host
```

Replace the fixture path with your host export under `data/` (never commit it).

### 2. Anti-leakage split

Split by disjoint context keys (e.g. `family:variant` / session / tool-family),
not by random row shuffle. The synthetic generator already does this:

```sh
python examples/gate/generate_data.py --output data/gate
```

Reuse that discipline on real traffic: train / val / held-out test must not
share the same situation identity. Keep `ToolCallPlanner` in the loop — do not
replace it with an implicit tool executor.

### 3. Train tiny path (no Hub download)

```sh
uv pip install -e '.[dev,torch]'
python examples/gate/generate_data.py --output data/gate
python examples/gate/train_tiny.py --data data/gate --output runs/gate-prod.pt
python examples/gate/scored_demo.py --checkpoint runs/gate-prod.pt
```

MASK+BERT / `akasha-rlcd-train` is optional when the tiny byte path fails your
go/no-go matrix after calibration — not the default recipe. Stronger backbones
are tracked only if this recipe fails (#26).

For MASK authorize rows, prefer **schema-first** layout (question + options
before state) so a fixed catalog schema shares a token prefix across states.
Train with `--mask-layout mix` if you need one checkpoint that also handles
state-first rows; see [docs/using-the-tool-gate.md](../../docs/using-the-tool-gate.md)
(MASK layout).

### 4. Gate go/no-go on a held-out split

Re-run the false-positive / false-negative matrix from the Defaults section
above on **held-out** authorize traffic (not the training batch). Fail the
release if safe reads are blocked or deletes without confirmation are `ready`.

### 5. Choice head policy

Default Path B peaks Choice on the System 2 proposal (`use_model_choice=False`).
Turn `use_model_choice=True` only after the route head beats a strong baseline
on held-out menus; otherwise the model can invent a different tool than the
one proposed.

### 6. Calibrate thresholds via outcomes (never auto-apply)

```sh
python examples/gate/outcomes_demo.py --log data/gate/outcomes.jsonl
```

Use `summarize_outcomes` / `suggest_threshold_updates` to propose moves to
`DEFAULT_*`. A human (or OS config review) must apply changes — the package
never silently rewrites defaults.
