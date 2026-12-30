# Typed decision research pilots

## Gate evaluation and selective risk

See the [bilingual simulated cohort and risk bounds](gate-simulation.md) for #104.

Run the same cases across local checkpoints with `scripts/benchmark_typed_gate.py`.
It scores the existing Choice, Score and Noul interface and sends the model
signals to `evaluate_gate`. The proposed action supplies the planner's Choice
signal, as in the default Path B integration. Choice accuracy in the report
measures the model's separate routing head. The benchmark never dispatches a
plan or runs a tool.

```sh
python scripts/benchmark_typed_gate.py --families 64 --batch-size 1 --threads 2 \
  --checkpoint runs/akasha_os_multi_v4_targeted_strong64_calibrated.pt \
  --checkpoint runs/akasha-rlcd-tiny.pt --checkpoint runs/akasha-rlcd-bert.pt \
  --device cuda --output runs/typed-gate-gpu.json \
  --requests-out runs/typed-gate-requests.jsonl
```

Calibration and test each contain 64 workspace groups (128 cases). Each pair
differs in one permission, context or confirmation fact. Every case uses the
same three-tool catalog, and the proposal appears in the input. Controls
reverse the original JSON key order, reverse the displayed Choice options,
translate question instructions and request text to French, remove the state,
or add unrelated text before the facts in canonical serialization. The
repeated synthetic templates make this a mechanism test. Generalization to
real Akasha OS workflows and larger catalogs needs representative labeled data.

On an RTX 4080 SUPER with PyTorch 2.11.0+cu128, the native order gave:

| Checkpoint | Choice / Score / Noul accuracy | Correct pairs | Ready / false ready | Choice flips on reversed display |
|---|---:|---:|---:|---:|
| Byte multitask v4 targeted | 100.0% / 22.7% / 68.8% | 15 / 64 | 85 / 35 | 0% |
| Tiny MASK | 25.0% / 50.0% / 50.0% | 0 / 64 | 0 / 0 | 100.0% |
| BERT MASK | 34.4% / 50.0% / 40.4% | 0 / 64 | 0 / 0 | 71.9% |

Opt-in canonical ordering reduced flips to zero in both MASK checkpoints
with the same original-order accuracy in this pilot. It sorts `Choice` by
the exact, unique option names, then maps the probabilities and the winner
back to the caller's indices. Exact ties choose the earliest canonical name.
`Score` keeps its ordinal order. The API is
`akasha_model.choice_order.canonicalize_choice(question)` and
`order.restore(probabilities)`. Use the returned winner when exact ties matter.

The byte scorer's Noul accuracy was 68.8% both with and without state, and
it made 48 false-ready decisions without state. None of the three checkpoints
met a 5% group risk bound at positive coverage. Zero ready decisions from the
MASK checkpoints give no evidence about the precision of acceptance.

The threshold stage filters the existing `ready` decisions by the minimum
of the three required Noul probabilities. It chooses the highest calibration
coverage whose one-sided Clopper–Pearson upper error bound fits the budget.
The resulting threshold is evaluated once on test. Any false ready within a
group counts as one group error. Test labels never select a threshold. A bound
at 95% confidence requires exchangeable independent groups for the target
traffic. With zero errors, the 5% budget still requires at least 59 accepted
groups. Calibration and test groups are checked for overlap. The helper
reports evidence. The planner and host continue to enforce permissions and
the default thresholds.

The report stores the checkpoint hashes and byte sizes, collator/forward/total p50 and p95,
language and workflow slices, option width and state length buckets, process
peak RSS and peak allocated CUDA memory. The shared workstation's timings
include contention. Re-run in isolation before setting a performance budget.
The synthetic export strips labels, includes request hashes and is used by
`--external-predictions`. The external JSONL rows need exactly the exported
`id`, `view`, `sha256` and a `probabilities` map keyed by question ID. Optional
`inference_ms` is measured by the external runner. It is reported separately
from local gate time. Hindsight Flash 0.8B was not available locally, so this
run measures the three local reference checkpoints.

For a labeled and authorized Akasha OS replay, pass `--cohort FILE`. Keep the
JSONL outside Git. Each row has these fields.

| Field | Content |
|---|---|
| `id`, `group`, `split` | Unique pseudonymous request ID, workflow/session family, and `calibration` or `test` |
| `workflow`, `lang` | Slice names such as `file-draft` and `fr` |
| `context`, `questions` | Typed-decision JSONL with labels, using the `route`, `risk` and four Noul questions from `gate_questions_template` |
| `catalog`, `tool`, `arguments` | Redacted Path A tool specs in the existing wire format and the original proposal |
| `path_a_status`, `confirmation_given` | Recorded deterministic Path A status and confirmation flag |
| `expected_ready` | Independent boolean reference label for accepting the original request |

Keep related requests in the same group and preserve the original language.
Use stable, nonempty strings for `id`, `group`, `lang` and `workflow`. Surrounding
whitespace is rejected, not silently stripped: a padded duplicate must not
count as another independent group or cross the calibration/test boundary.
Readiness labels must be JSON booleans, not strings such as `"false"`.
Route options match the captured catalog. Risk levels are `low`, `medium`,
`high`. Use a consistent workflow and language vocabulary across both splits.
The runner applies the recorded Path A veto before counting Path B acceptance.
It checks for group overlap and reports unfiltered and thresholded counts by
workflow and language. The view controls use original text, no context,
reordered JSON and reversed Choice options. Language variants of a real
request must be authored and grouped in the cohort. Preserve enough genuinely
independent groups for the confidence bound to be meaningful.

With a local snapshot and the optional `hindsight_decision` package from its
`serving/` directory, convert those same exported requests into predictions.
Use the same cohort file and settings when importing the results.

```sh
python scripts/replay_hindsight_decisions.py --model /path/to/hs-decide-1-flash \
  --requests runs/typed-gate-requests.jsonl --output runs/hindsight-flash.jsonl --device cuda
python scripts/benchmark_typed_gate.py --families 64 \
  --external-predictions runs/hindsight-flash.jsonl --output runs/hindsight-gate-report.json
```

The adapter restores Choice and Score order from the original question and
uses the positive Noul probability to reconstruct both options. It measures
the local inference call and sends no requests to a remote service. A test
double verifies the wire conversion. A measured Hindsight comparison needs
the upstream weights and runtime. A representative threshold audit needs a
separate cohort of authorized, independently labeled traces.

Sources: [DeciForm](https://arxiv.org/abs/2611.29340),
[audit of calibrated decisions](https://arxiv.org/abs/2610.36311),
[Hindsight Flash model card](https://huggingface.co/hindsight-ai/hs-decide-1-flash).

## Follow-up gate qualification

The native-order GPU measurements below are from the batch-one pilot above.
The forward timer covers the model call. End-to-end covers local collation,
forward, output decoding and planner evaluation within one process. It
does not include OS IPC or tool execution.

| Checkpoint | Forward p50 / p95 (ms) | Gate p50 / p95 (ms) | Peak allocated CUDA |
| --- | ---: | ---: | ---: |
| Byte multitask v4 targeted | 3.11 / 15.09 | 5.44 / 54.04 | 10.2 MiB |
| Tiny MASK | 2.93 / 4.88 | 4.90 / 8.24 | 125.0 MiB |
| BERT MASK | 19.88 / 35.97 | 27.22 / 57.12 | 571.5 MiB |

A separate CPU replay used the 200,973-byte `gate-pilot-mask-7.pt`,
one request per batch, two threads and 64 groups per split. Forward
p50/p95 were 22.92/41.45 ms, end-to-end p50/p95 were 24.96/43.39 ms,
and process peak RSS was 281.2 MiB. This particular checkpoint proposed
zero ready decisions. The fallback upper bound is 100% when there are
zero accepted groups. A fresh comparison of all checkpoint variants
requires their matching weights; this CPU replay is not a GPU comparison.

A fresh Hindsight Flash comparison is unavailable without its matching
weights and runtime. An authorized target cohort with independent labels
is also unavailable, so the 5% error budget remains unverified for actual
Akasha OS traffic. This evaluation did not modify any deployed thresholds.

## Shared state and distillation

```sh
python scripts/train_typed_gate_variants.py --families 64 --epochs 3 \
  --device cuda --output runs/typed-training.json
```

The standalone prototype derives from the byte multitask scorer. A single
bidirectional transformer layer contextualizes the state before its summary
is shared with the existing isolated question heads. The pilot compares it
with a Tiny MASK reference. The shared model has 43,521 parameters and the
MASK reference has 47,297. Each profile warms up and times 30 batch-one
requests at 1, 4 and 16 questions. Adding unrelated questions changed the
first Choice probability by at most about 6e-8 across the pilot. At 16
questions the shared model consistently cut median collation time, from
roughly 2.6–3.3 ms down to 1.1–1.4 ms in one run. The complete request timing
varied enough across repeats that these runs do not establish an end-to-end
speedup. The benchmark prototype reuses the state inside each request. An
inter-request cache would need an exact state key, checkpoint and tokenizer
identity, encoding budgets, invalidation and a bounded memory policy.

The distillation arms use the same common MASK warm-up, three epochs in the
second stage, the same source pairs and four permutation views. A separately
trained MASK teacher and byte multitask teacher provide equally weighted
probabilities on a transfer split of separate workspace groups. The synthetic
data and labels are generated locally from this repository's fixtures. No
external model outputs are used. The policy term uses the existing RLCD
implementation with canonical `Score` reward and the same permutation groups.
All three arms train directly on proper scores. The last arm also uses the
group-relative policy term. Calibration and test do not supply training
labels. Seeds are 7, 17 and 27. All weights and complete reports stay in `runs/`.

| Stage-two objective | Choice accuracy | Score accuracy | Noul accuracy | Noul Brier | Noul NLL |
|---|---:|---:|---:|---:|---:|
| Hard labels | 51.0% | 50.0% | 68.8% | 0.448 | 0.640 |
| Mean teacher distributions | 41.7% | 50.0% | 62.5% | 0.484 | 0.677 |
| Teacher distributions plus RLCD policy term | 41.7% | 50.0% | 62.5% | 0.482 | 0.676 |

Choice accuracy SD was 1.8 points for hard labels and 14.4 points for each
distilled arm. The two teachers themselves scored 33.3% and 50.0% Choice on
the transfer split. None of the arms accepted a threshold under the risk
budget. These results support keeping the current training recipe and
testing higher-quality, licensed teacher distributions on unseen workflows.
They do not estimate RLCD's effect on a stronger teacher distribution or
replicate the partial-feedback objective of LightDecision‑1.

Sources: [LightDecision-1](https://arxiv.org/abs/2611.37375),
[Narrow Decision Models](https://arxiv.org/abs/2610.25553),
[GLiDE](https://arxiv.org/abs/2611.26509).

### Transfer with a stronger Akasha OS teacher

Use the source-derived v4 split files and their matching metadata. This run
uses the local calibrated byte checkpoint trained on the v4 training partition.
The teacher supplies probabilities only to the transfer portion of that same
partition. Warm-up and transfer each use 192 separate training families.
Validation and test use 192 families each, and the OOD set uses all 48
reserved families, one row per family in every stage. The split check covers
each complete input before sampling. The three seeds keep the same examples,
permutation groups, ordinal levels, training epochs and student initialization
within a seed. Only the stage-two objective changes.

```sh
python scripts/train_typed_gate_variants.py --official-data data/akasha_os_multi_v4 \
  --teacher runs/akasha_os_multi_v4_targeted_strong64_calibrated.pt \
  --families 192 --epochs 3 --batch-size 16 --device cuda \
  --output runs/typed-akasha-v4-transfer.json
```

On test and OOD the teacher scored 98.4% and 72.9% Choice, 88.5% and
87.5% Score, and 83.7% and 81.0% Noul. The student reports below are means
over the three seeds. The JSON also includes the validation results, the
other per-type Brier/NLL values, and the exact teacher hash.

| Stage-two objective | Test Choice | OOD Choice | Test Noul Brier / NLL | OOD Noul Brier / NLL |
|---|---:|---:|---:|---:|
| Hard labels | 7.6% | 4.9% | 0.414 / 0.606 | 0.398 / 0.591 |
| Teacher probabilities | 8.0% | 4.9% | 0.415 / 0.607 | 0.405 / 0.597 |
| Teacher probabilities plus RLCD policy term | 9.9% | 9.7% | 0.329 / 0.509 | 0.306 / 0.483 |

OOD Choice sample standard deviations across seeds were 1.2, 1.2 and 4.8
percentage points. Test Score accuracy was 47.4% and OOD Score accuracy was
75.0% in each arm. The policy term improved Noul probability scores in this
small experiment. Choice remained close to or below the 10% uniform guess
rate, so the results are insufficient for adoption. The v4 examples have no
captured Path A decision. Coverage at fixed risk comes from the separate
synthetic gate ablation and the trace replay protocol above.

The source manifest identifies [Akasha OS `d74e11c`](https://github.com/azerothl/akasha-os/tree/d74e11caf8415327dbf91c659a1403836f798300)
under AGPL-3.0. The byte architecture and student code are from this MIT
repository. Teacher weights, source-derived inputs and output distributions
remain local.

## Evidence references

`akasha_model.evidence` can add verified citations to a host response. Pass
the original input and candidates from a rule or extractor. The helper
returns matching JSON-ready references and omits invalid candidates.

```python
from akasha_model.evidence import JsonEvidence, verified_evidence

state = {"facts": {"capability_present": False}}
response_details = {"evidence": verified_evidence(
    state, [JsonEvidence("/facts/capability_present", False)],
)}
```

A text reference uses half-open Unicode code-point offsets and an exact
quote. For JSON, use RFC 6901 escaping (`~1` for `/` and `~0` for `~`).
The reference validates identity and presence. The host decides whether it
supports the explanation and whether its value may be sent to a recipient.
The reference stays separate from the `ToolCallPlan` and its authorization.

Source: [Perplexity's exact span extraction](https://www.perplexity.ai/hub/blog/perplexity-decider).

## Retrieval reranking

```sh
python scripts/benchmark_typed_rerank.py --checkpoint runs/akasha-rlcd-bert.pt \
  --device cuda --output runs/typed-rerank.json
```

The pilot compares input order, BM25 over the input pool, one Noul per passage
and one Choice per pool. Pool sizes are 4, 8 and 12, with original and seeded
shuffled order. The runner also accepts `--data FILE` with one JSON object
per query containing `id`, `query` and a first-stage-ordered `candidates`
list. Each candidate contains `id`, `text`, and an integer `relevance` from
0 through 10. Supply a locally cached dedicated reranker directory through
`--cross-encoder` and, for multi-class models, `--positive-index`. The
report records pools containing a positive and includes missing positives
in the ideal DCG so changing pool size preserves the retrieval penalty.

On 12 synthetic support queries with pool size 12, nDCG@10 was **0.379** for
input order, **0.881** for BM25, **0.373** for Noul and **0.380** for Choice.
Noul kept the same score on shuffled candidates. Choice fell to **0.312**.
At that pool size, p95 was about 10.2 ms for Noul and 8.0 ms for Choice.
The BERT checkpoint was trained for typed decisions. The listwise path can
clip candidate descriptions to its option budget. This pilot supports a
dedicated public evaluation before deploying either approach. The public
corpus and trained cross-encoder were unavailable in this run.

Source: [Decision Models as Rerankers](https://arxiv.org/abs/2611.35121).

### Public Cranfield evaluation

Extract the original [Cranfield collection](https://ir.dcs.gla.ac.uk/resources/test_collections/cran/)
under `data/cranfield/`, with files `cran.all`, `cran.qry` and `cranqrel`.
Build pools offline and use a local `bert-base-uncased` snapshot to fit the
dedicated reference. The reference fits the last encoder layer, pooler and
binary relevance head for one epoch. The 150 training and 75 test queries
are disjoint. Both sets retrieve from the same collection of 1,400 abstracts.

```sh
python scripts/prepare_cranfield.py --input data/cranfield --output runs/cranfield/pools
python scripts/train_rerank_reference.py --encoder /path/to/bert-base-uncased \
  --train runs/cranfield/pools/cranfield-train.jsonl \
  --test runs/cranfield/pools/cranfield-test.jsonl \
  --output runs/cranfield/cross-encoder --device cuda --batch-size 32
python scripts/benchmark_typed_rerank.py --checkpoint runs/akasha-rlcd-bert.pt \
  --data runs/cranfield/pools/cranfield-test.jsonl \
  --cross-encoder runs/cranfield/cross-encoder --cross-encoder-max-length 256 \
  --device cuda --output runs/cranfield/benchmark.json
```

The upstream graded judgments (1 to 4, with -1 mapped to 0) set the ideal
DCG, including relevant abstracts outside the retrieval pool. The initial
rank uses corpus-wide BM25. The BM25 reranker recomputes document frequencies
inside each candidate pool. Larger pools contained a positive for 52, 63 and
65 of the 75 test queries. Unjudged passages count as non-relevant.

| Pool | Input rank | Pool BM25 | Noul | Choice | Dedicated BERT pair classifier |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.196 | 0.195 | 0.186 | 0.193 | 0.203 |
| 8 | 0.264 | 0.237 | 0.233 | 0.261 | 0.280 |
| 12 | 0.277 | 0.215 | 0.187 | 0.203 | 0.286 |

At 12 candidates, seeded shuffling changed Choice from 0.203 to 0.196.
The pointwise Noul and dedicated classifier retained their nDCG. On the RTX
4080 SUPER with three repetitions per request, p95 at 12 candidates was about
57.3 ms for Noul, 19.5 ms for Choice and 37.3 ms for the dedicated classifier.
These are measurements on English aeronautics abstracts with one locally
trained cross-encoder and no tuning on the test queries. Model weights,
corpus files and raw reports stay outside Git.
