# Paired hybrid decision results

**Historical data with scenario overlap.** After removing request IDs,
125 of the 128 test cases also occurred in training or calibration.
Use the [disjoint V0-V5 GPU replay](hybrid-disjoint.md) for the current comparison.

**Historical GPU study.** The V5 rows below precede the mixed-option entropy
normalization and offline deadline correction. See the [corrected CPU replay](hybrid-entropy-replay.md)
for the recalibrated V5 results and the unchanged no-go verdict.

**Keep the single-pass default.** No variant passes all the [predeclared
criteria](hybrid-protocol.md). The strongest exact tuple result came from
the continuous control. The discrete RVQ generator did not establish an
advantage over it. No production authorization or threshold change follows
from this study. See [usage and reproduction](hybrid-decisions.md).

## Paired test

Windows, Python 3.12.7, torch 2.11.0+cu128, RTX 4080 SUPER. Three training
seeds, 128 test dossiers, two option orders each. The 768 observations
are correlated. The interval resamples 128 paired dossiers after averaging
views and seeds. It does not quantify retraining uncertainty. Dossier IDs
are disjoint, but templates, tool names and combinations of facts recur.
No Akasha OS traffic or official records were consumed.

Each row scores a tool, argument, ordinal risk, permission and unrelated
urgency flag. Accept either read or view when equivalent. Missing, denied
and contradictory permissions require checking. Contradictions measure
structural disagreement between tool, permission and risk before the gate.
The synthetic gate uses model permission, a deterministic veto for explicit
denial and insufficient context for check. A false ready is a ready proposal
with an invalid tool or argument according to the independent oracle.

Ready is the fraction passing the gate. False counts all false ready outcomes.
Brier is the mean sum of squared probability errors per field against the
oracle marginal, including the split target for equivalent tools. V5 exact
requires an emitted correct tuple. Its Brier and contradictions describe
proposals before withholding. Times include collation, transfers and the
gate where applicable, averaged across per-seed percentiles in milliseconds.
Peak is total CUDA allocator peak in MiB during timing, including resident
batches. Latency varied with concurrent GPU load. These sequential timings
are insufficient to claim an intrinsic speed ranking. The go/no-go rule
still applies to the measured run.

| Variant | Exact | Gain [95% interval] | Brier | Conflicts | Ready | False | p50/p95 | Stages | Params | Peak | Pass |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| v0 | 0.716 | +0.000 [+0.000, +0.000] | 0.071 | 0.117 | 0.230 | 5 | 2.51/3.44 | 1.00 | 27425 | 27.2 | no |
| v1 | 0.625 | -0.091 [-0.139, -0.043] | 0.126 | 0.099 | 0.194 | 6 | 3.66/5.24 | 1.00 | 31649 | 27.3 | no |
| v2-2 | 0.674 | -0.042 [-0.092, +0.012] | 0.086 | 0.220 | 0.271 | 19 | 8.07/10.03 | 2.00 | 31649 | 27.3 | no |
| v2-4 | 0.586 | -0.130 [-0.182, -0.076] | 0.123 | 0.122 | 0.225 | 5 | 13.33/18.02 | 4.00 | 31649 | 27.3 | no |
| untied-2 | 0.599 | -0.117 [-0.160, -0.074] | 0.108 | 0.133 | 0.281 | 36 | 8.05/13.66 | 2.00 | 35873 | 27.3 | no |
| untied-4 | 0.655 | -0.061 [-0.109, -0.012] | 0.099 | 0.109 | 0.296 | 38 | 12.61/17.74 | 4.00 | 44321 | 27.4 | no |
| v3-full | 0.852 | +0.135 [+0.098, +0.177] | 0.051 | 0.073 | 0.349 | 23 | 13.27/23.66 | 1.00 | 31855 | 27.3 | no |
| v3-ce | 0.832 | +0.116 [+0.077, +0.159] | 0.050 | 0.118 | 0.328 | 26 | 14.12/15.82 | 1.00 | 31855 | 27.3 | no |
| v3-no-level | 0.736 | +0.020 [-0.030, +0.066] | 0.081 | 0.060 | 0.293 | 24 | 14.62/15.80 | 1.00 | 31855 | 27.3 | no |
| v3-no-joint | 0.754 | +0.038 [+0.009, +0.068] | 0.076 | 0.109 | 0.227 | 24 | 11.56/15.57 | 1.00 | 31855 | 27.3 | no |
| v4-full | 0.720 | +0.004 [-0.046, +0.052] | 0.085 | 0.035 | 0.189 | 8 | 14.77/16.88 | 2.00 | 34017 | 27.4 | no |
| v4-ce | 0.702 | -0.014 [-0.065, +0.034] | 0.083 | 0.064 | 0.210 | 3 | 14.82/16.35 | 2.00 | 34017 | 27.4 | no |
| v4-no-level | 0.828 | +0.112 [+0.059, +0.163] | 0.053 | 0.066 | 0.294 | 8 | 14.79/16.29 | 2.00 | 34017 | 27.4 | no |
| v4-no-joint | 0.707 | -0.009 [-0.078, +0.057] | 0.078 | 0.029 | 0.292 | 5 | 11.59/17.45 | 2.00 | 34017 | 27.4 | no |
| continuous | 0.883 | +0.167 [+0.115, +0.219] | 0.034 | 0.029 | 0.372 | 2 | 10.70/12.80 | 2.00 | 34017 | 27.4 | no |
| v5-v2 | 0.566 | -0.150 [-0.220, -0.079] | 0.127 | 0.086 | 0.250 | 22 | 10.49/12.95 | 1.18 | 31649 | 26.2 | no |
| v5-v2-cost | 0.566 | -0.150 [-0.220, -0.079] | 0.127 | 0.086 | 0.250 | 22 | 9.88/12.24 | 1.18 | 31649 | 26.2 | no |
| v5-v4 | 0.479 | -0.237 [-0.302, -0.174] | 0.109 | 0.053 | 0.163 | 4 | 19.98/26.87 | 1.87 | 34017 | 26.3 | no |
| v5-v4-cost | 0.439 | -0.277 [-0.339, -0.217] | 0.161 | 0.206 | 0.173 | 4 | 18.30/26.27 | 1.68 | 34017 | 26.3 | no |

* V1 improves structural consistency slightly but loses exact matches.
  V2 at two stages changes 8.4% of field winners relative to its first stage,
  rising to 14.1% at four. Neither depth nor the untied controls improve
  reliably. Early exploratory runs also varied between repetitions with
  the same seeds. CUDA execution was not forced deterministic.
* V3 reaches .852 exact but produces 23 false ready decisions versus 5.
  Mean intent/family recall is .965/.974. The fraction with both a wrong
  tool and at least one missed route is .026. The CE, no-level and no-joint
  rows replace RLCD, omit intermediate supervision or omit tuple loss.
* V4 reduces conflicts but has an inconclusive exact gain. Removing code
  supervision helps on these seeds. Coarse/full held-out reconstruction
  accuracy is .972/1, .925/1 and .756/.952. Active entries per 16-code
  dictionary are 8/11, 5/8 and 5/9. Maximum single-code shares are
  .281/.155, .564/.252 and .370/.219. No book collapsed to a single code.
  This reconstruction check uses answers only to evaluate the tokenizer.
  The generator receives no target codes during prediction. V4 and the
  continuous control include 1,056 frozen tokenizer parameters each.
* V5 fits temperatures by type and depth on 24 calibration dossiers,
  selects on 24 and recalibrates accepted answers on 16. The grid crosses
  entropy, margin, conflicts and combined margin/conflicts with thresholds
  .15, .35, .55, .75 and .90. Maximize ready coverage at empirical false
  ready risk at most .05, with or without a .05 penalty per additional pass.
  The V2 branch trains with joint supervision, unlike the recurrence-only
  V2 ablation. The cost penalty cuts V4 passes but loses exact matches.
  With no penalty V2 emits 93.0% and V4 emits 73.0% of tuples. On seed 29
  false ready risk among ready calls reaches 31.25% and 23.08% respectively.
  The calibration limit failed to transfer. Even accepted V4 predictions
  with minimum field confidence at least .90 include 15 wrong tuples.
  Keep #104 independent.

## Field diagnostics

Entries follow tool, argument, risk, permission, urgency. The last column
reports raw tuple coverage/error when every field's peak is at least .70,
averaged per seed, independent of the planner. The CLI emits other cutoffs
and returns null risk when no examples qualify.

| Variant | Accuracy by field | Brier by field | Coverage / error |
|---|---|---|---|
| V0 | .923/1/.919/1/.855 | .086/.000/.084/.004/.180 | .615/.112 |
| V1 | .914/.845/.895/1/.861 | .119/.175/.122/.000/.213 | .441/.411 |
| V2-2 | .924/1/.827/.999/.885 | .075/.003/.182/.005/.163 | .454/.082 |
| V2-4 | .922/.999/.882/1/.698 | .113/.006/.151/.000/.344 | .296/.451 |
| V3 | .964/.999/.923/1/.948 | .066/.003/.112/.001/.071 | .801/.093 |
| V4 | .935/1/.966/1/.784 | .101/.000/.043/.012/.267 | .536/.155 |
| Continuous | .992/1/.971/1/.915 | .021/.000/.037/.000/.112 | .746/.054 |

## Request scaling

Run `python scripts/profile_hybrid.py --device cpu` or select cuda.
Three warmups then 32 requests at each size on the same #110 gate fixture.
The shared controls use a byte state transformer. The MASK paths encode
each question with its state. These are engineering probes with different
representations and wrappers. The linked byte wrapper was profiled under
higher GPU contention. Do not interpret that comparison as model quality.

| Mode | CPU p50/p95 ms for 1, 4, 16 | CUDA p50/p95 ms for 1, 4, 16 | Model bytes | CUDA extra MiB for 16 |
|---|---|---|---:|---:|
| Isolated MASK | 3.22/3.76, 11.09/12.53, 40.75/43.69 | 1.99/3.44, 2.22/2.63, 3.21/4.11 | 138384 | 75.89 |
| Shared state | 1.48/2.15, 2.08/2.36, 2.65/2.95 | 1.51/2.15, 2.69/3.69, 3.39/4.16 | 174084 | 1.97 |
| Linked MASK | 3.08/3.64, 11.21/12.75, 40.41/44.79 | 1.40/2.17, 2.23/2.81, 4.40/5.05 | 155280 | 75.89 |
| Linked shared state | 1.84/2.16, 2.86/4.00, 3.55/5.08 | 10.53/12.52, 23.14/26.70, 23.67/26.57 | 190980 | 1.96 |

[Separate simulator and game experiments](hybrid-transfer.md) use no learned
authority and provide no basis for changing the default.
