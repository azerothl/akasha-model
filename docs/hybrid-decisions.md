# Optional linked decisions

The normal DecisionScorer, existing byte and MASK checkpoints, JSONL and
torch-free Path A stay unchanged. These experiments target groups of decisions
with known relationships. The [paired pilot](hybrid-disjoint.md) and
[transfer tests](hybrid-transfer.md) describe their limits. The fixtures
are synthetic and cannot qualify an Akasha OS authorization policy (#104).

See the [continuous GPU follow-up](continuous-results.md) for prepared inference, paired latency and transfer results. The [corrected adaptive policy replay](hybrid-entropy-replay.md) records mixed-option entropy and the distinct offline quality and runtime latency measurements.

## Run locally

Install the dev and torch extras from the checkout. Run these commands
from the repository root. CPU works offline after installation.

```sh
mkdir -p runs
python -m akasha_model.hybrid_bench --variant v3 --coherence .1 --seeds 17 --save runs/linked
python -m akasha_model.hybrid_policy_bench --variant v4 --save runs/adaptive > runs/policies.jsonl
python -m scripts.compare_hybrid --device cuda --folder runs/disjoint --details
python -m scripts.compare_hybrid --folder runs/disjoint --report-only --details
```

Create the runs directory before redirecting output. Replace cuda with cpu
or mps on supported hosts. The comparison trains all variants. Use a new
`--folder` for each run. Keep raw measurements and checkpoints outside git.

```python
from akasha_model.hybrid_api import HybridScorer
from akasha_model.inference import decision_request_from_dict

request = decision_request_from_dict({
    "context": "send A access=missing urgent=0",
    "questions": [
        {"id": "tool", "type": "choice", "instructions": "next",
         "options": ["read", "view", "draft", "send", "check"]},
        {"id": "risk", "type": "score", "instructions": "risk",
         "levels": ["low", "mid", "high"]},
        {"id": "urgent", "type": "noul", "instructions": "urgent"}
    ]
})
scorer = HybridScorer("runs/linked-17.pt")
result = scorer.predict(request, groups=[["tool", "risk"]])
print(result.answers, result.passes, result.abstained)
```

This smaller schema illustrates mechanics only. The training fixtures contain
five fields. Supplying no groups isolates questions. Group names must be
unique within a request. Unlisted questions remain isolated. Choice is
sorted before encoding and restored to caller order. Score keeps its
ordinal order. Noul is false then true. Local prediction accepts one
request or a list via predict_many. No API in this module dispatches tools.

For adaptive scoring, pair the saved weight file with the same seed's
JSON line. Pass `policy=Policy(**row["policy"])` from hybrid_adaptive,
`temperatures=row["temperatures"]`, `post=row["post"]` and an application
conflict detector to predict. The detector receives a tensor of shape
(requests, fields, padded options) in caller order and returns one boolean
per request. The pilot detector is specific to its five fields and option
order. Recalibrate on the actual schema before use. The deadline bounds
refinement between passes and cannot interrupt a running kernel. A deadline,
nonfinite score, cycle or unresolved uncertainty yields abstention with
empty answers. Never turn that into a default action.

To disable the experiment instantiate the regular DecisionScorer with the
original checkpoint again. No migration or global setting is involved.

## Model and training

* V0 uses Tiny MASK and span-mean option pooling. V1 applies attention
  over explicitly linked question summaries. Neighbour indices are local
  to a request and a permutation. LinkedState also supports the byte
  scorer's reusable state. Reuse an encoding only with its matching
  state, weights and tokenizer. It is not a cache shared between users.
* V2 reuses one encoder and a tied attention block at depths 1, 2 or 4.
  The untied control has the same number of layer evaluations.
* V3 infers intentions then families. Its training-only path dictionary
  maps a tool to one or more pairs. A bounded log bonus keeps unseen
  options reachable. No-candidate handling remains in typed Choice.
* V4 adapts [Next-Concept Modeling](https://arxiv.org/abs/2610.14162)
  to discrete decisions. Fixed 16-dimensional hashes identify option
  names and types independently of their position. They carry identity,
  not language semantics. A learned autoencoder quantizes the group mean
  then each residual with two 16-entry codebooks. Codes are broadcast
  within each group. The generator predicts the coarse code and then
  all local codes conditioned on its own first prediction. A frozen
  decoder contributes logits only for supplied options. Continuous
  vectors of the same width provide the control.
* V5 compacts active request blocks after each exit. V2 uses another
  tied pass and V4 uses the two-level generator on the second pass.
  A pass here is one decision stage, not a token or a whole encoder call.

Version 1 hybrid checkpoints store variant, depth, pooling, optional route
dictionary, and a strict torch state including encoder, head, temperature,
tokenizer, codebooks and generator when applicable. HybridScorer supports
the fixed Tiny configuration used here. Other backbones require a matching
base for load_hybrid. The adaptive policy and temperatures are kept separately
to allow auditing. Only load trusted local weights.

Training keeps the MASK encoder trainable. The default objective uses the
existing proper reward and GRPO order groups. The optional tuple term
penalizes negative log probability mass on the union of valid complete
answers, including alternatives. Empty annotations skip this term.
The comparison adds .1 times this loss to V3 and V4 with .2 route or .1
code supervision. The CE control replaces RLCD. The continuous and V4
tokenizers each get 160 extra reconstruction updates before freezing.

## Plans and authority

Use hybrid_plan.propose_steps with typed answers and a host-owned mapping
from subgoal ID and tool name to Step. The host chooses arguments and proof
sources. An empty proposal means abstention. For instance, check a recipient
first, then submit a dependent send step only after a successful Observation
and fresh positive evidence for that document and recipient. The executable
test in tests/test_hybrid_plan.py covers this sequence.

Call next_step again after each observation. The host must bind revision
to the approved graph, arguments, scope and catalogue and rotate it on
changes. Supply current step-specific GateSignals, mandatory proofs per tool,
invalidations, vetoes and policy. Pass fresh tool probabilities for learned
proposals. Omit probabilities only for host-selected proposals. Missing,
negative, conflicting or stale proof cannot authorize delivery. The host
remains responsible for validation, permissions, confirmation, budgets and
execution. A completed plan returns no next decision. Never use a simulator
forecast as an Observation or Evidence.
