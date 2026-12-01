# Local typed decisions

Install the `torch` extra for a local byte or MASK checkpoint. The Python and
JSONL interfaces score `Choice`, `Score` and `Noul` together. The checkpoint
loader uses local weights and, for Hugging Face MASK encoders, a local encoder
snapshot.

The [JSONL and Python tutorial](documentalist/learn/score-local-requests.md)
uses the byte checkpoint available in the v0.4.0 checkout. See the
[API reference](documentalist/reference/typed-decisions.md) for request fields,
limits and CLI options.

```sh
akasha-decide --checkpoint runs/akasha-rlcd-tiny.pt --input requests.jsonl \
  --batch-size 8 --canonical-choice
```

Each input line contains the existing typed JSONL shape. Inference needs no
labels. Without `--input`, the command reads standard input.

```json
{"context":{"request":"Review the latest note."},"questions":[{"id":"route","type":"choice","instructions":"Which route fits?","options":["read","list","unknown","missing"],"no_candidate":"unknown","insufficient_context":"missing"},{"id":"risk","type":"score","instructions":"Rate the risk.","levels":["low","medium","high"]},{"id":"target","type":"noul","instructions":"Is the target named?"}]}
```

Every nonblank line returns its one-based `line` and either `answers` or
`error`. Answers are keyed by question ID. Choice keys are the original
option names. Score keys are level indices expressed as strings and its
`value` is the expected index. Noul uses `false` and `true` keys and returns a
Boolean `value`. Canonical Choice sorts model inputs by name and restores the
caller's probability order. It retains a deterministic name-based tie break.

```python
from akasha_model import ChoiceQuestion, DecisionRequest, NoulQuestion, OptionSpec
from akasha_model.inference import DecisionScorer

scorer = DecisionScorer("runs/akasha-os-multitask.pt", canonical_choice=True)
state = {"request": "Read notes.txt"}
request = DecisionRequest(state, (
    ChoiceQuestion(
        "route", "Which action fits?",
        tuple(map(OptionSpec, ("read", "list", "none", "missing"))),
        no_candidate="none", insufficient_context="missing",
    ),
    NoulQuestion("target", "Is a concrete target given?"),
))
answers = scorer.predict(request)
many = scorer.predict_many([request, request])
```

The two optional Choice fields refer to actual menu options. With either
field set, the response exposes `status` as `selected`, `no_candidate` or
`insufficient_context`. The latter two have a null `value` and keep the
original probabilities, including the probability of the corresponding menu
option. The [read-only gate example](../examples/typed_decisions/gate_read.py)
shows how to present clarification or escalation through authority-profile
conventions and preserve the deterministic Path A veto. Model scores can
add abstention after an authoritative `ready` decision. The example runs no
tool. Deploying a new acceptance threshold remains subject to #104.

## Extracting evidence

Attach optional `evidence_rules` to a request. Rules associate a question ID
and selected answer with complete supporting sentences or named JSON field
values. Use the option name for Choice, the most likely level index as text
for Score and `true` or `false` for Noul.

```json
{"context":"♫ Approval is granted. The report is ready.","questions":[{"id":"approved","type":"noul","instructions":"Was approval given?"}],"evidence_rules":[{"question_id":"approved","answer":"true","sentences":["Approval is granted."]}]}
```

For JSON state, use `"fields":{"approved":true}`. Extraction looks through
the original input and verifies each match. Text offsets are half-open Unicode
code-point offsets. Pointers use RFC 6901 escaping. Python hosts may supply
`allow_evidence` to filter references before they are returned. The local
extractor matches the caller's known sentences and field values. It cannot
establish entailment across arbitrary prose. A question with rules receives
an empty evidence list when none apply.

## Reusing an encoded state

```python
scorer = DecisionScorer("runs/akasha-os-multitask.pt", cache_bytes=262144)
handle = scorer.prepare_state(request.state)
answers = scorer.predict(request, prepared=handle)
```

This is opt-in for byte checkpoints. An instance-local LRU bounds stored
tensor bytes. A prepared handle must match the original state and scorer.
Evicted or cleared handles require another `prepare_state` call. MASK
continues to encode state jointly with each question. Measure reuse with the
request mix and hardware of the host.

## Local passage ranking

Install the `transformers` extra when using a cross-encoder.

```python
from akasha_model.rerank import LocalReranker, Passage

ranker = LocalReranker("runs/cranfield/cross-encoder", fallback_to_input=True)
ranked = ranker.rank("Where is the local model stored?", [
    Passage("offline", "Load a local checkpoint from the application directory."),
    Passage("training", "Use held-out families to evaluate the trained checkpoint."),
])
```

Without a checkpoint, the first-stage order is returned with null scores.
Explicit weights use a local Transformers sequence-classification snapshot
in safetensors format. A configured fallback uses input order if the
snapshot is missing. Ties keep input order. The default window is 32
candidates and the default token budget is 512 per pair. Enable the
cross-encoder only for a use case where the measured ranking justifies it.

## Static interface captures

```sh
uv pip install -e '.[captures]'
python examples/typed_decisions/captures_demo.py --out runs/interface-captures
```

The demo generates original interface captures, trains the compact profile
on two layouts and evaluates a third. The local PNG/JPEG interface accepts
one static image, at least 32 × 24 and at most 4,194,304 pixels, within 16 MiB.
This profile recognizes the example interface's three sections and its
confirmation dialog. It provides a context signal for the host.

```python
from akasha_model import ChoiceQuestion, NoulQuestion, OptionSpec
from akasha_model.captures import CaptureScorer

capture = CaptureScorer("runs/interface-captures/capture.pt")
answers = capture.predict("runs/interface-captures/capture-000.png", (
    ChoiceQuestion("active_section", "Which section is active?",
                   tuple(map(OptionSpec, ("overview", "activity", "settings")))),
    NoulQuestion("confirmation_dialog", "Is a confirmation dialog displayed?"),
))
```

## Reproducing the evaluations

`scripts/benchmark_typed_features.py` measures direct and prepared inference
for 1, 4 and 16 questions and times the evidence extractor. Add
`--official-data data/akasha_os_multi_v4` to measure the distinct abstention
statuses on disjoint test and OOD families. Add the cached cross-encoder and
MASK checkpoint to compare ranking on 24 bilingual questions derived from
the public Akasha Model documentation.

```sh
python scripts/benchmark_typed_features.py \
  --checkpoint runs/akasha_os_multi_v4_targeted_strong64_calibrated.pt \
  --official-data data/akasha_os_multi_v4 \
  --cross-encoder runs/cranfield/cross-encoder \
  --rerank-checkpoint runs/akasha-rlcd-bert.pt --device cuda \
  --output runs/typed-features.json
```

Use the [Cranfield recipe](typed-decision-pilots.md#public-cranfield-evaluation)
to build the dedicated reference. The capture demo compares its learned
profile against blank images and closed-vocabulary template OCR followed by
text rules. Holdout screenshots vary in layout, palette, language and
resolution. All generated screens, weights and raw reports stay outside Git.

### Results on the development workstation

With the calibrated byte v4 checkpoint, a prepared lexical state occupied
65,792 tensor bytes. The paired measurements alternated execution order
across 120 warmed requests per size. They showed identical probabilities
with and without reuse.

| Questions | CPU p95 direct / reused | RTX 4080 SUPER p95 direct / reused |
|---:|---:|---:|
| 1 | 1.38 / 0.92 ms | 10.53 / 7.83 ms |
| 4 | 2.57 / 1.92 ms | 20.46 / 18.02 ms |
| 16 | 2.83 / 2.37 ms | 20.80 / 18.25 ms |

Process peak RSS was 496 MiB on CPU and 1,132 MiB on CUDA. The prepared
path reduces repeated work on this checkpoint. The first call also pays
the cost of creating the encoding and initializing its device kernels.
The six lexical evidence cases returned all four expected references and
zero extraneous references, with a CPU p95 of 0.015 ms for extraction.

| Choice cohort | Families | Brier | NLL | Selected coverage |
|---|---:|---:|---:|---:|
| Akasha OS v4 test | 511 | 0.030 | 0.056 | 57.5% |
| Akasha OS v4 OOD | 48 | 0.490 | 1.889 | 39.6% |
| Authored controls, four cases per family | 6 | 1.165 | 13.482 | 50.0% |

The authored controls include full menus, absent candidates, ambiguous
requests and removed state. The existing byte checkpoint recognized
2 of 6 absent-candidate rows and 4 of 12 insufficient-context rows.
These results describe a routing signal. They establish no production
acceptance threshold.

With 12 candidates on the public documentation corpus, input BM25 scored
0.659 nDCG@10, within-pool BM25 scored 0.681 and the opt-in cross-encoder
scored 0.611. Their recall@10 was 87.5%, 87.5% and 79.2%, respectively.
The cross-encoder's CUDA p95 was 71 ms and its scores were unchanged when
the candidate pool was shuffled. The default retains first-stage order.

On the 72 generated holdout captures, the learned CPU profile reached
100% for both decisions at about 4.5 ms p95, compared with 33.3% Choice
and 50% Noul on blank frames. Template OCR reached 100% Choice and 61.1%
Noul at about 4.1 ms p95. The CUDA run reached 100% on both tasks, with
5.9 ms p95 and 18 MiB peak allocated CUDA memory during inference. The
CPU process peak, including demo training, was 996 MiB. The OCR reference
recognizes the demo's printed vocabulary
and uses its known regions. These results cover the generated interface
profile. Captures from unrelated applications need their own training and
evaluation.
