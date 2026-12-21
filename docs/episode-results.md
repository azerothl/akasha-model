# Factorized NCM and transfer with labelled examples

Keep V0 as the default. The [joint CUDA Graphs and multi-workflow latent
models](adaptive-joint-results.md) answer different questions. Joint decoding
still leads on the official typed decisions. Factorization improves familiar
CLINC workflows, but transfer depends heavily on retrieving labelled examples.

## Official typed decisions

Rerun on a GeForce RTX 4080 SUPER with PyTorch 2.11 + CUDA 12.8.
Means over seeds 17, 29 and 41, using existing checkpoints and the unchanged
1,000 training, 100 validation, 100 risk and 400 test cases across four schemas.
Exact requires the whole tuple. Times are mean per-seed p95 for one prepacked
request after 32 warmups, without example retrieval.

| Model | Exact % | Field % | Graph p95 ms |
| --- | ---: | ---: | ---: |
| Current V0 | 4.25 | 47.73 | 0.658 |
| Joint NCM | 15.75 | 60.47 | 1.042 |
| Latent interactions | 14.42 | 60.87 | 1.082 |
| Learned routing | 15.50 | 60.45 | 1.134 |

For an additional test, sample 160 training rows per schema and seed. Fit
memory weights across schemas on temperature validation using two example
groups, then freeze them for eight other groups on test. Joint decoding mixes
tuple scores with votes based on JSON provenance TF-IDF, filtered context and
predicted codes. V0 uses lexical similarity with its product of field scores.
With 0, 4 and 16 examples, joint exact was **15.75, 15.42 and 14.01%**.
V0 reached **4.25, 6.74 and 9.51%**. These are familiar schemas. The CLINC
head below has a different output space and was not applied to these records.

## Four changes to the CLINC experiment

1. **Separate concepts.** Predict operation, timing/account constraints and
   write/monetary effects with three four-way codes. Each head sees a projection
   of native state, filtered context and predicted NCM code probabilities.
   Upstream predictions condition later heads without revealing gold fields.
   A cross-domain cosine loss aligns matching concepts and separates different
   ones. These fields are proxies derived from intent labels, not observed
   consequences. Combine factor and joint tuple probabilities geometrically.
2. **Mask workflows.** Omit a rotating source domain on each of 160 AdamW
   updates (batch 100, learning rate 0.003). Also fit four independent
   leave-one-domain-out replicas per seed. Rebuild intent heads and pair tables
   from the other three domains and common auxiliary data before fitting
   factors. This provides unfamiliar validation examples without training on
   the four target domains. The extra fits increase total compute.
3. **Detect unfamiliar inputs and estimate error separately.** Fit a novelty
   classifier with extra weight on lexically distant familiar cases. Estimate
   error using confidence, margin, entropy, inter-model disagreement,
   dispersion and distances to training and support examples. Use alternating
   validation thirds for memory fitting, risk fitting and threshold selection.
4. **Adapt without test-time training.** Learn attention over word and
   trigram TF-IDF, native state and factor similarities using masked replicas.
   Mix the resulting labelled tuple votes with the model prior. Compare with
   a lexical-only V0 memory on the same examples and rotate labels as a
   negative control. The learned support share was 99.5% and the lexical
   coefficient dominated (16.67 versus 1.80 for native state).

### Held-out queries

Use [CLINC Plus](https://huggingface.co/datasets/clinc/clinc_oos) as in the
previous study. Travel, finance, planning and dining supply 1,600 training,
320 validation and 480 test queries. Automotive, shopping, device and leave
supply 120 unseen test queries each. Leave maps balance and usage to the
same personal status tuple. Request status adds timing and a request also
adds a write. The five fields follow hand-authored mappings.

Average probabilities over three seeds before choosing the tuple. V0 gets
160 updates on the source mix. For each target workflow we supply the correct
example bank from its training split, excluding test queries. Each of ten
draws supplies one or four examples per intent. The 480 queries repeat across
draws. Known domains use one fixed bank each. This curated setup assumes
workflow identity is available. Only the zero-example rows measure transfer
without target labels.

| Predictor | Known exact % | Unseen exact % |
| --- | ---: | ---: |
| V0 | 36.25 | 8.96 |
| Frozen joint | 4.79 | 0.00 |
| Previous multi-workflow latent | 86.67 | 6.88 |
| Factors alone | 95.83 | 11.25 |
| Joint plus factors | 95.83 | 10.83 |
| With 4 examples | 91.67 | 72.50 |
| With 16 examples | 93.75 | 86.40 |
| V0 plus lexical memory, 4 | — | 72.33 |
| V0 plus lexical memory, 16 | — | 85.83 |

Mean correct tuples per 120 queries by domain follow.

| Examples | Automotive | Shopping | Device | Leave |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 15 | 7 | 8 | 22 |
| 4 | 81 | 93 | 93.6 | 80.4 |
| 16 | 105.5 | 102.8 | 105.8 | 100.6 |

Unseen field accuracy rose from 57.88% to 86.37% and 93.55%. At 16 examples
exact ranged from 389 to 438 of 480. NCM beat lexical memory on six of ten
draws by a mean **0.56 percentage points** across all draws. Rotating labels
reduced exact to 20.90% with four and 14.27% with sixteen. The small advantage
over retrieval alone is inconclusive.

### Detection and abstention

At the 90th percentile of familiar validation scores the novelty classifier
flagged 409/480 unseen (110, 106, 106 and 87 respectively) and 33/480 familiar
queries. AUROC was 0.959 using each query once and half credit for ties.
Using memory only on flagged inputs reduced unseen 16-example exact to 74.65%.

Zero-example unseen error Brier score fell from 0.2355 with familiar-only
calibration to 0.1495 with masked workflows and 0.1446 with extra weight on
confident errors. Familiar Brier worsened from 0.0298 to 0.0509.
At the familiar validation 80th percentile of predicted risk capped at 0.5,
only 2/17 accepted unseen queries were correct without examples, compared
with 405/406 familiar. With four examples, 2,529/3,013 accepted unseen
predictions were correct. With sixteen, 3,331/3,469 were correct
(96.02% accuracy at 72.27% coverage, 138 errors in 4,800 repeated trials).
Familiar accuracy on accepted predictions was 377/385 with sixteen.

### CUDA Graphs on CLINC

Three-model ensembles, 32 warmups and 480 rotating single requests on the
first draw. Timings include buffer copies and CPU readback, with the risk
gate for the factorized NCM and confidence for the lexical control. They
exclude query preparation, example encoding and the separate novelty detector.
Check direct execution against replay every fifteenth request.

| Predictor | Median ms | p95 ms |
| --- | ---: | ---: |
| V0 | 0.848 | 1.348 |
| Previous multi-workflow latent | 1.700 | 2.514 |
| Joint plus factors | 2.163 | 2.974 |
| With 4 examples | 2.276 | 3.227 |
| With 16 examples | 2.305 | 3.194 |
| V0 plus lexical memory, 16 | 0.991 | 1.507 |

At 2.37 times V0 p95, the sixteen-example NCM exceeds the twofold ceiling
even with a prepared example bank. The official and CLINC timings measure
different workloads and should only be compared within their own tables.

## Reproduction

Follow the [previous recipe](adaptive-joint-results.md#reproduction) through
adaptive_transfer.py, including the official and latency reruns. Use CUDA,
two OpenMP threads and the repository on PYTHONPATH. Generated evidence and
weights stay under runs/episodes. Run in order from the repository root.

```sh
python scripts/episode_data.py
python scripts/episode_fit.py
python scripts/episode_audit.py
python scripts/episode_latency.py
python scripts/episode_official.py data/typed_decisions
```
