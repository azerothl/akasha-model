# Mixed-option uncertainty and adaptive policy replay (#133, #135)

**Historical data with scenario overlap.** After removing request IDs,
125 of the 128 test cases also occurred in training or calibration.
Use the [disjoint V0-V5 GPU replay](hybrid-disjoint.md) for the current comparison.

**Decision: keep V0 as the default.** The hybrid pilot stays optional. This
CPU rerun repairs the V5 measurement after two review findings; it neither
qualifies production risk nor replaces the historical full V0–V5 GPU study.
The V5 rows in [the earlier GPU table](hybrid-results.md) used the previous
entropy and batch-timeout logic and must not be interpreted as measurements
of the corrected policy.

## Correctness changes

The old entropy signal divided by the log of the widest padded option axis.
A binary uniform distribution `[0.5, 0.5]` is maximally uncertain (normalized
entropy 1), but adding a certain five-option sibling reduced that signal to
`ln(2)/ln(5) = 0.431`. At threshold .5, the old Tiny V2 typed API emitted
`false` on the tied Noul after one pass without abstaining. Normalize each
field by the log of its actual valid option count, then take the maximum.

The regression uses the same uncertain field alone, with a certain five-option
sibling, and in reversed field order. In all three layouts, the corrected
policy reaches two passes and abstains if the tie remains; the certain control
exits after one pass. No runtime permission, confirmation, or Path A gate
has been changed.

The old calibration/replay shared a one-second deadline across all rows in a
batched population. Offline quality replay now uses a constant clock to measure
uncertainty and pass budgets independently of batch size. Forced calibration
checks that the requested stage count is reached; zero-budget refusal still
applies. The timed singleton loop keeps the actual runtime clock and reports
its separate pass and abstention counts. `single_abstained` includes all
withheld outcomes, not only timeouts. Nothing changes the runtime timeout.

## Reproduction

Code revision `b23a038ebb035d03d779a3e70cbe71687abb2152`; Linux x86_64,
AMD EPYC 9V74 cloud CPU, Python 3.12.16, PyTorch 2.16.0+cpu, two OpenMP/MKL
threads per benchmark process. Some runs overlapped with other tests/replays;
latencies are exploratory, **not an intrinsic speed comparison**. No CUDA or
MPS run was performed for this correction. No datasets or checkpoints were
fetched. The local synthetic protocol is unchanged: 128 train, 64 calibration
(24/24/16), 128 held-out distinct test dossiers, two option orders and seeds
17, 29, 41. The 768 observations per row are correlated, not 768 independent
cases. Temperatures and policy are selected only on calibration. Matched fixed
V2/V4 controls use the V5 training loss (RLCD + coherence .1); V0 uses its
original reference objective. Fixed and adaptive calibration differ by design.

From the installed checkout:

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p runs/entropy-replay
python -m akasha_model.hybrid_bench --device cpu --variant v0 > runs/entropy-replay/v0.jsonl
python -m akasha_model.hybrid_bench --device cpu --variant v2 --depth 2 --coherence .1 > runs/entropy-replay/v2-fixed.jsonl
python -m akasha_model.hybrid_bench --device cpu --variant v4 --coherence .1 > runs/entropy-replay/v4-fixed.jsonl
python -m akasha_model.hybrid_policy_bench --device cpu --variant v2 > runs/entropy-replay/v5-v2.jsonl
python -m akasha_model.hybrid_policy_bench --device cpu --variant v4 > runs/entropy-replay/v5-v4.jsonl
```

## Corrected held-out comparison

Exact means correctly delivered tuples, counting withheld outcomes as not
delivered. Coverage is the fraction not withheld; ready is the fraction passing
the simulated gate and is a distinct metric. Brier is mean squared probability
error per field as in the paired synthetic protocol, not the joint Brier of the
separate typed-decisions dataset. False ready counts all 768 correlated attempts.
Gain and interval average views/seeds per distinct dossier, then bootstrap paired
differences with the frozen protocol. Latency p50/p95 averages per-seed percentile
measurements of singleton requests after warmup. Passes are batch quality passes.

| Variant | Exact | Gain [95% interval] | Brier | Coverage | Ready | False ready | Passes | p50/p95 ms | Pass all criteria |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| V0 reference | .723 | +.000 [+.000, +.000] | .070 | 1.000 | .227 | 3 | 1.00 | 2.74/6.26 | reference |
| V2 fixed | .562 | -.160 [-.216, -.103] | .127 | 1.000 | .236 | 4 | 2.00 | 4.15/6.39 | no |
| V4 fixed | .715 | -.008 [-.065, +.050] | .080 | 1.000 | .174 | 4 | 2.00 | 2.83/3.33 | no |
| V5-V2 | .378 | -.345 [-.402, -.286] | .145 | .564 | .141 | 8 | 1.49 | 3.58/7.59 | no |
| V5-V2 cost .05 | .440 | -.283 [-.342, -.223] | .142 | .751 | .148 | 9 | 1.36 | 3.80/8.31 | no |
| V5-V4 | .452 | -.271 [-.332, -.208] | .107 | .621 | .160 | 3 | 1.87 | 4.20/5.22 | no |
| V5-V4 cost .05 | .605 | -.117 [-.186, -.049] | .142 | .964 | .212 | 10 | 1.74 | 3.80/6.97 | no |

V0 has 27,425 parameters / 109,712 state bytes; V2 has 31,649 / 126,608;
V4 has 34,017 / 136,080. Adaptive inference reuses its corresponding fixed
model. No CPU peak memory measurement was taken; the prior GPU peak results
remain historical. Structural contradiction rates for V0/V2/V4 fixed were
.117/.121/.031; V5-V2 without/with cost .154/.118, V5-V4 .031/.056.

A second corrected V5-V4 run on the same three seeds returned identical
selected policies, per-dossier hits, Brier, false-ready counts, batch passes and
singleton abstention counts for all six cost/seed rows. Timings are not pooled
and the rerun is not counted as new independent data.

For the adaptive policies, the runtime singleton loop measured 64 dossiers per
seed after five warmups. The following are the selected calibration policies
and held-out false-ready risk among ready decisions, not deployment thresholds.
The number of singleton abstentions is out of 192 measured requests; the
remaining values are averages over those requests.

| Policy | Seed 17 signal / cutoff / risk | Seed 29 | Seed 41 | Single passes | Single abstentions |
|---|---|---|---|---:|---:|
| V5-V2 | conflict/.15/4.44% | margin/.90/50% | margin/.75/3.64% | 1.47 | 82 |
| V5-V2 cost .05 | conflict/.15/4.44% | conflict/.15/35.71% | margin/.75/3.64% | 1.36 | 37 |
| V5-V4 | entropy/.35/0% | entropy/.55/25% | conflict/.15/0% | 1.87 | 73 |
| V5-V4 cost .05 | margin/.90/10.39% | margin/.90/50% | conflict/.15/0% | 1.76 | 0 |

Even the corrected entropy-selected RVQ policy fails the paired quality gate;
seed 29's conditional false-ready risk reaches 25%. A zero-error subset is not
proof of a 5% bound. With 25 independently accepted dossiers, zero errors gives
an exact one-sided 95% upper bound of about 11.3%; at least 59 independent
accepted dossiers with zero errors are needed even for a single 5% bound. The
separate official corpus includes repeated views/seeds and synthetic labels.
Do not treat their repetition as independent evidence or a human ground truth.
#104 still requires the representative independently annotated target cohort.

This replay addresses the V5 correction and is intentionally narrower than the
unchanged V0–V4 experiments in the historical GPU study (V1, V3, ablations and
continuous control). Both studies support keeping V0. The optional API, budget
limits, checkpoint opt-in, and fallback are documented in
[hybrid-decisions.md](hybrid-decisions.md). No checkpoint or raw run logs are
published. There is no production threshold change and no release from this
experiment.

Validation: full Linux CPU suite on the corrected code, 443 tests passed,
18 skipped, 26 subtests passed. The six mixed-option API regression cases and
the offline deadline regression are included. Historical Windows and CUDA
measurements remain separate.
