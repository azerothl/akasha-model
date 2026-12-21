# Continuous representations on the RTX 4080 SUPER

**Keep the current default.** Repeated schemas can now use CUDA graphs.
The continuous model clears the synthetic criteria with natural and shuffled
menus averaged together. It fails the false-ready count criterion when the
options are sorted as in the local hybrid API. None of these synthetic
measurements qualifies production authorization under #104.

## Reproduce

From a checkout installed with torch and dev extras, use a CUDA-enabled
PyTorch build. The run used Windows, Python 3.12.7, PyTorch 2.11.0+cu128
and two OpenMP threads. Store outputs locally. Capture JSONL as UTF-8.

```sh
python scripts/continuous_fit.py
python scripts/continuous_quality.py > runs/continuous/quality.jsonl
python scripts/continuous_latency.py > runs/continuous/time.jsonl
python scripts/continuous_report.py
python scripts/continuous_risk.py
python scripts/continuous_ids.py
python scripts/continuous_transfer.py data/typed_decisions --epochs 1
python scripts/continuous_transfer.py data/typed_decisions --epochs 3
```

The last commands use existing converted LocalLLaMA/typed-decisions files.
The synthetic and official runs use separate weights and data. No private traffic
or official test rows enter fitting. CUDA training varies across runs, so
the numbers below come from one matched set of weights.

## Latency

Each arm gets 24 warmups followed by the same 512 single requests per order
and seed. Reverse arm order on alternating dossiers and rotate execution
modes. Measure from host packing through CPU probability readback and the
same planner/oracle assessment. This excludes checkpoint loading, graph
setup, network I/O, evidence rendering and user-facing answer formatting.
Numbers are means of three per-seed percentiles in ms, using canonical Choice order.

| Path | V0 p50 / p95 / p99 | Continuous p50 / p95 / p99 |
|---|---|---|
| Eager | 2.041 / 3.406 / 4.138 | 3.611 / 5.951 / 7.408 |
| Prepared | 1.470 / 2.554 / 3.214 | 2.628 / 4.433 / 6.078 |
| Prepared with CUDA graph | 0.484 / 0.803 / 1.067 | 0.645 / 1.205 / 1.706 |

With the natural menu, graph p95 was .771 ms for V0 and 1.095 ms for
continuous. All winners and ready decisions agreed across execution modes.
Maximum absolute probability difference was under 0.000002. Graph setup
took 8–395 ms across captures including cold starts. Use this path only
when a schema repeats. These timings supersede the sequential comparison
for latency on this GPU. They are not a device-independent service guarantee.

## Matched synthetic cohorts

Follow the [frozen protocol](continuous-protocol.md). Each record has five
typed fields. A ready call is false if its tool or argument is incompatible
with the independent oracle. The joint control adds tuple supervision to V0.
The linked control adds cross-question attention to that control. Continuous
adds the learned continuous coarse and residual vectors, decoder and auxiliary
loss, with 160 extra autoencoder updates. This comparison does not isolate
the cost of pretraining. All models receive 160 decision updates.

| Cohort and order | Arm | Exact tuple | Brier | False ready / ready |
|---|---|---:|---:|---:|
| Original 128 × 2 | V0 | 71.74% | .0705 | 3 / 175 |
| Original 128 × 2 | Continuous | 88.28% | .0339 | 2 / 287 |
| New 512 × 2 | V0 | 70.87% | .0745 | 34 / 646 |
| New 512 × 2 | Joint | 73.57% | .0747 | 27 / 695 |
| New 512 × 2 | Linked | 62.70% | .1153 | 9 / 745 |
| New 512 × 2 | Continuous | 85.12% | .0399 | 16 / 1110 |
| New 512 sorted | V0 | 58.92% | .0934 | 44 / 205 |
| New 512 sorted | Continuous | 85.29% | .0442 | 45 / 555 |

Counts pool three seeds. In the two-view confirmation cohort the paired
gain was 14.26 percentage points (95% dossier bootstrap interval 11.91–16.50).
The sorted cohort reuses those same dossiers. Its error rate among ready
decisions falls from 21.46% to 8.11% but the absolute number increases by
one. The conservative criterion fixes the count. The errors concentrate
on seed 17 (45/160 for continuous, 44/186 for V0). Seeds 29 and 41 have
zero false ready on these 512 IDs. Benchmarking with the public prepared
hybrid API reproduced the counts.

## Independent risk and nuisance checks

Use sorted choices on a further 512 calibration IDs (832–1343) and 1024
test IDs (1344–2367). The optional extra abstention threshold maximizes
coverage with a one-sided 95% Clopper–Pearson upper error bound of 5%
on calibration. It cannot grant permissions. No threshold was installed.

| Seed | V0 fixed false / ready | Continuous fixed false / ready | Continuous after selection | Upper test bound |
|---|---|---|---|---:|
| 17 | 91 / 343 | 3 / 233 | No qualifying threshold | undefined |
| 29 | 1 / 5 | 0 / 383 | 0 / 381 | .783% |
| 41 | 0 / 50 | 0 / 346 | 0 / 341 | .875% |

No V0 threshold qualified here. The synthetic generator has just 48 distinct
combinations of underlying facts. Repeat each without an ID and with four
different ID suffixes. The ready outcome changes on 10/7/7 combinations for
V0 and 8/4/2 for continuous (seeds 17/29/41). Changing irrelevant text
can still change an authorization signal. The independent IDs do not imply
independent workflow diversity. Never promote a seed chosen on test outcomes.

## Official typed-decisions transfer

Separate training on the local converted official splits. No synthetic examples
are mixed in. Keep every sixth training record for calibration (200), use
1,000 for fitting and evaluate the unchanged 400 test records (2,000 fields).
Tiny width 32, one layer, 384 byte tokens, 192-token schema budget, four
records per batch with two order views in training, one natural view at test.
All five questions per record share a group for the linked and continuous
models. Use RLCD on provided distributions. No tuple loss here because
the dataset supplies no oracle of alternative complete tuples. Continuous
receives 250 additional tokenizer updates. Long contexts are truncated.
The 384-token research models are separate from the 160-token latency pilot.

| Epochs | Model | All five correct | Field accuracy | Brier |
|---:|---|---:|---:|---:|
| 1 | V0 | 3.92% | 46.23% | .1939 |
| 1 | Continuous | 4.75% | 45.60% | .1944 |
| 3 | V0 | 4.42% | 47.65% | .1865 |
| 3 | Linked | 4.33% | 48.15% | .1854 |
| 3 | Continuous | 5.25% | 48.38% | .1836 |

At three epochs the paired exact gain over V0 is +.83 percentage points
(95% interval −.67 to +2.33). Against linked alone it is +.92 points
(−.25 to +2.08). Field accuracy changes by workflow, V0 to continuous:
agent traces 33.00% to 34.13%, invoices 54.87% to 56.93%, customer
service 44.93% to 43.33%, security incidents 57.80% to 59.13%.
This is a low-budget transfer check. It cannot establish a general gain
or stand in for the representative Akasha OS authorization cohort.

## Prepared inference

After fitting, use the [request example](hybrid-decisions.md) with a continuous
checkpoint and its matching schema. For example, with an existing typed
`request` whose tool and risk questions are linked:

```python
from akasha_model.hybrid_api import HybridScorer

scorer = HybridScorer("runs/continuous/continuous-29.pt", device="cuda")
prepared = scorer.prepare(request, groups=[["tool", "risk"]], graph=True)
result = prepared.predict(request.state)
```

The example seed illustrates the file format only. Prepare once outside
concurrent CUDA work. Supply new state to each call. Rebuild when questions,
groups, weights, device or calibration change. Calls on one runner are
serialized. Static tensors include the schema, semantic keys and masks.
The byte state is re-encoded and transferred into a fixed-length buffer
before each replay. Padding and truncation match the original Tiny model.
No past answer is reused. Use graph=False for prepared eager inference,
or scorer.predict for changing schemas. No model selection, production gate,
planner threshold or default device behavior changes.
