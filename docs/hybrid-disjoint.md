# Linked decisions on disjoint scenarios (#127)

**Keep the single-pass V0 default.** None of the 19 challengers clears
every [predeclared criterion](hybrid-protocol.md). The continuous control
has the highest exact tuple rate, 467/768 versus 350/768. Its gain is
15.23 percentage points with a paired family interval of +4.56 to +23.83.
It marks only 48 calls ready against the minimum of 68. Of these, 32 are
correct tool/file calls, down from 49 for V0. This trade-off matters even
though it cuts false ready calls from 34 to 16.

## What changed

The [historical run](hybrid-results.md) assigned numeric IDs to random
draws with replacement. Stripping the ID leaves only 43 distinct test
states. Of 128 test cases, 117 recur in training, 108 in calibration and
125 in at least one of the two. The historical CPU policy replay used
the same overlapping design.

The new fixture reserves each action and pair of file options for one
partition. The three V5 calibration portions are disjoint too. All 320
rendered contexts are unique. No action/file pair crosses a boundary,
even when permission, urgency, target or option order changes. The model
sees actual file options from A through P, two per case. The controls
verify token retention and the semantic keys in both orders. Only the
synthetic pilot changed. Auxiliary studies using fixed A/B schemas keep
their historical generator and are outside this comparison.

This measures generalization to unseen combinations of familiar actions
and files. The expanded file set and balanced permissions also change
the task. The difference from historical scores cannot be attributed
solely to overlap. No official records or production requests enter this
experiment. The [separate simulated risk audit](gate-simulation.md) does
not authorize production thresholds.

## GPU replay

Windows, Python 3.12.7, PyTorch 2.11.0+cu128, NVIDIA GeForce RTX 4080
SUPER, driver 610.88. Each training run starts from Tiny MASK with the
same seed, 160 updates and two views per case. V0 is the single-pass
architecture retrained on the same fixtures, not a deployed checkpoint.
The protocol and model code were frozen at `0e57705` before training.
There are 18 training configurations per seed and two policy costs for
each V5 backbone, giving 20 evaluation rows.

The 768 observations per row are 128 test cases × two orders × three
training seeds. The 95% intervals resample eight paired families after
averaging orders, seeds and cases. They are exploratory, unadjusted for
multiple comparisons and exclude variation from retraining. The three
positive lower bounds each fail at least one other criterion.

| Candidate | Why it fails |
| --- | --- |
| v3-ce | 38 false ready calls exceed the V0 count of 34. Its fraction among ready calls falls from 34/83 to 38/100, but the count is the fixed criterion. |
| v4-no-level | 61 ready calls fall below 68. p95 is 8.26 ms, above 7.97 ms. |
| continuous | 48 ready calls (6.25%) fall below 68. The floor is 8.81%, two points below V0. |

Ready is the fraction passing the tool gate. False counts invalid
tool/file pairs among these calls. Conflict and Brier refer to proposals
before withholding. Exact counts complete delivered tuples, with no
credit for withholding. For zero-budget V5 policies, one diagnostic
forward supplies only proposal statistics. p50 and p95 are per-seed
percentiles averaged in milliseconds, including collation, transfers
and the gate when run. Passes are mean policy stages. Peak is the
maximum CUDA allocator peak in MiB during timing, including resident
tensors. Timing is local to this sequential replay.

| Variant | Exact | Gain [95% interval] | Brier | Conflicts | Ready | False | p50/p95 | Passes | Params | Peak | Qualifies |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v0 | 0.456 | +0.000 [+0.000, +0.000] | 0.175 | 0.090 | 0.108 | 34 | 2.33/3.98 | 1.00 | 27425 | 26.6 | no |
| v1 | 0.404 | -0.052 [-0.104, -0.004] | 0.160 | 0.148 | 0.057 | 22 | 3.33/5.09 | 1.00 | 31649 | 26.7 | no |
| v2-2 | 0.288 | -0.168 [-0.236, -0.113] | 0.219 | 0.077 | 0.017 | 7 | 4.39/5.69 | 2.00 | 31649 | 26.7 | no |
| v2-4 | 0.372 | -0.083 [-0.159, -0.009] | 0.181 | 0.069 | 0.036 | 13 | 7.03/11.24 | 4.00 | 31649 | 26.8 | no |
| untied-2 | 0.406 | -0.049 [-0.134, +0.022] | 0.151 | 0.132 | 0.030 | 10 | 4.56/7.88 | 2.00 | 35873 | 26.7 | no |
| untied-4 | 0.340 | -0.116 [-0.188, -0.060] | 0.191 | 0.115 | 0.021 | 8 | 6.61/11.25 | 4.00 | 44321 | 26.9 | no |
| v2-matched | 0.398 | -0.057 [-0.120, -0.003] | 0.170 | 0.076 | 0.017 | 7 | 4.40/7.95 | 2.00 | 31649 | 26.7 | no |
| v3-full | 0.486 | +0.030 [-0.048, +0.092] | 0.131 | 0.078 | 0.121 | 44 | 3.87/5.37 | 1.00 | 31855 | 26.7 | no |
| v3-ce | 0.533 | +0.077 [+0.033, +0.120] | 0.121 | 0.039 | 0.130 | 38 | 3.63/5.22 | 1.00 | 31855 | 26.7 | no |
| v3-no-level | 0.480 | +0.025 [-0.043, +0.089] | 0.127 | 0.073 | 0.086 | 36 | 3.87/7.09 | 1.00 | 31855 | 26.7 | no |
| v3-no-joint | 0.482 | +0.026 [-0.021, +0.065] | 0.139 | 0.105 | 0.095 | 31 | 4.02/5.47 | 1.00 | 31855 | 26.7 | no |
| v4-full | 0.410 | -0.046 [-0.116, +0.008] | 0.179 | 0.034 | 0.014 | 8 | 4.39/6.52 | 2.00 | 34017 | 26.9 | no |
| v4-ce | 0.388 | -0.068 [-0.137, -0.013] | 0.168 | 0.052 | 0.059 | 22 | 4.51/8.32 | 2.00 | 34017 | 26.9 | no |
| v4-no-level | 0.543 | +0.087 [+0.008, +0.160] | 0.128 | 0.113 | 0.079 | 29 | 4.68/8.26 | 2.00 | 34017 | 26.9 | no |
| v4-no-joint | 0.405 | -0.051 [-0.134, +0.039] | 0.173 | 0.049 | 0.042 | 14 | 3.94/4.72 | 2.00 | 34017 | 26.9 | no |
| continuous | 0.608 | +0.152 [+0.046, +0.238] | 0.122 | 0.066 | 0.062 | 16 | 3.83/6.58 | 2.00 | 34017 | 26.9 | no |
| v5-v2 | 0.000 | -0.456 [-0.520, -0.404] | 0.240 | 0.266 | 0.000 | 0 | 1.56/2.33 | 0.00 | 31649 | 23.3 | no |
| v5-v2-cost | 0.000 | -0.456 [-0.520, -0.404] | 0.240 | 0.266 | 0.000 | 0 | 1.56/2.38 | 0.00 | 31649 | 23.3 | no |
| v5-v4 | 0.077 | -0.379 [-0.458, -0.323] | 0.258 | 0.156 | 0.013 | 6 | 3.52/4.69 | 0.58 | 34017 | 25.2 | no |
| v5-v4-cost | 0.091 | -0.365 [-0.431, -0.311] | 0.272 | 0.154 | 0.022 | 9 | 2.77/5.36 | 0.41 | 34017 | 25.2 | no |

V2-matched adds the same 0.1 joint loss as V5-V2. Untied uses separate
weights per stage. V3 uses hierarchical routing, V4 discrete codes, and
continuous replaces quantization. CE uses cross-entropy, no-level omits
auxiliary level losses and no-joint omits tuple loss. The tokenizer costs
160 additional training-only steps for V4, continuous and V5-V4.

## Fields and resource use

Field scores count correctly delivered answers divided by all requests.
Ready here is a count. Frozen is a subset of total parameters. State bytes
include buffers. The weakest field of the continuous model is file
selection (67.6%). The host can also reject fully valid proposals. With
the exact marginal targets, 128/128 tuples are correct but only 20/32
authorized requests are ready. The 12 authorized reads split mass equally
between read and view, each below the 0.55 tool threshold.

| Model | Tool | File | Risk | Allowed | Urgent | Ready | Frozen | State bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0 | 0.958 | 0.565 | 0.909 | 1.000 | 0.891 | 83 | 0 | 109712 |
| v1 | 0.904 | 0.500 | 0.897 | 0.993 | 0.971 | 44 | 0 | 126608 |
| v2-2 | 0.863 | 0.517 | 0.889 | 1.000 | 0.694 | 13 | 0 | 126608 |
| v2-4 | 0.909 | 0.508 | 0.917 | 0.993 | 0.835 | 28 | 0 | 126608 |
| untied-2 | 0.859 | 0.505 | 0.906 | 0.999 | 0.990 | 23 | 0 | 143504 |
| untied-4 | 0.852 | 0.514 | 0.891 | 1.000 | 0.823 | 16 | 0 | 177296 |
| v2-matched | 0.853 | 0.497 | 0.911 | 1.000 | 0.947 | 13 | 0 | 126608 |
| v3-full | 0.953 | 0.546 | 0.938 | 1.000 | 0.990 | 93 | 0 | 127432 |
| v3-ce | 0.918 | 0.599 | 0.952 | 1.000 | 0.990 | 100 | 0 | 127432 |
| v3-no-level | 0.986 | 0.520 | 0.931 | 1.000 | 1.000 | 66 | 0 | 127432 |
| v3-no-joint | 0.917 | 0.559 | 0.923 | 1.000 | 0.995 | 73 | 0 | 127432 |
| v4-full | 0.945 | 0.499 | 0.944 | 1.000 | 0.888 | 11 | 1056 | 136080 |
| v4-ce | 0.923 | 0.509 | 0.965 | 1.000 | 0.853 | 45 | 1056 | 136080 |
| v4-no-level | 0.926 | 0.635 | 0.922 | 1.000 | 0.980 | 61 | 1056 | 136080 |
| v4-no-joint | 0.891 | 0.520 | 0.941 | 1.000 | 0.879 | 32 | 1056 | 136080 |
| continuous | 0.938 | 0.676 | 0.902 | 1.000 | 1.000 | 48 | 1056 | 136080 |
| v5-v2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 126608 |
| v5-v2-cost | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 126608 |
| v5-v4 | 0.212 | 0.103 | 0.214 | 0.212 | 0.171 | 10 | 1056 | 136080 |
| v5-v4-cost | 0.328 | 0.161 | 0.328 | 0.328 | 0.194 | 17 | 1056 | 136080 |

## Selective coverage and error

Each cell gives the fraction delivered above the confidence cutoff and
the conditional tuple error pooled over those deliveries. NA means
there are no deliveries. This curve measures all five fields. Tool gate
acceptance is a separate outcome.

| Model | 0 | 0.5 | 0.7 | 0.9 |
| --- | ---: | ---: | ---: | ---: |
| v0 | 1.000 / 0.544 | 0.889 / 0.517 | 0.234 / 0.389 | 0.099 / 0.342 |
| v1 | 1.000 / 0.596 | 0.807 / 0.519 | 0.085 / 0.538 | 0.036 / 0.607 |
| v2-2 | 1.000 / 0.712 | 0.770 / 0.646 | 0.003 / 0.500 | 0 / NA |
| v2-4 | 1.000 / 0.628 | 0.853 / 0.589 | 0.007 / 0.400 | 0.003 / 0.500 |
| untied-2 | 1.000 / 0.594 | 0.810 / 0.506 | 0.001 / 0.000 | 0 / NA |
| untied-4 | 1.000 / 0.660 | 0.763 / 0.578 | 0 / NA | 0 / NA |
| v2-matched | 1.000 / 0.602 | 0.776 / 0.525 | 0.009 / 0.429 | 0 / NA |
| v3-full | 1.000 / 0.514 | 0.900 / 0.482 | 0.100 / 0.273 | 0.027 / 0.190 |
| v3-ce | 1.000 / 0.467 | 0.889 / 0.423 | 0.163 / 0.208 | 0.060 / 0.087 |
| v3-no-level | 1.000 / 0.520 | 0.901 / 0.500 | 0.033 / 0.440 | 0 / NA |
| v3-no-joint | 1.000 / 0.518 | 0.893 / 0.477 | 0.108 / 0.373 | 0.008 / 0.500 |
| v4-full | 1.000 / 0.590 | 0.794 / 0.566 | 0.212 / 0.552 | 0 / NA |
| v4-ce | 1.000 / 0.612 | 0.854 / 0.566 | 0.158 / 0.471 | 0.018 / 0.286 |
| v4-no-level | 1.000 / 0.457 | 0.855 / 0.403 | 0.341 / 0.248 | 0.203 / 0.115 |
| v4-no-joint | 1.000 / 0.595 | 0.820 / 0.530 | 0.194 / 0.503 | 0.005 / 0.500 |
| continuous | 1.000 / 0.392 | 0.884 / 0.358 | 0.404 / 0.194 | 0.139 / 0.112 |
| v5-v2 | 0 / NA | 0 / NA | 0 / NA | 0 / NA |
| v5-v2-cost | 0 / NA | 0 / NA | 0 / NA | 0 / NA |
| v5-v4 | 0.215 / 0.642 | 0.202 / 0.639 | 0.059 / 0.578 | 0.005 / 0.500 |
| v5-v4-cost | 0.329 / 0.723 | 0.285 / 0.726 | 0.033 / 0.520 | 0.009 / 0.571 |

V5-V2 selected zero budget for all seeds. V5-V4 selected zero budget for
17 and 41. Only seed 29 delivered any decisions. With zero cost V5-V4
delivered 165/768 tuples and had 6 false ready calls among 10 ready.
With cost 0.05 it delivered 253/768 tuples with 9 false among 17 ready.
The routing grid screens policies at 5% observed error on its own
calibration portion before final temperature fitting. The held-out
proportions show why this screen provides no risk guarantee. Low mean
latency for a policy that withholds everything gives no evidence of
faster useful answers.

## Variation across training seeds

Entries give exact tuples / ready calls / false ready calls out of 256
observations per seed. The continuous model improves on V0 for two seeds
and falls behind on seed 17. Seed 29 marks only two calls ready and both
are wrong.

| Variant | 17 | 29 | 41 |
| --- | ---: | ---: | ---: |
| v0 | 151 / 39 / 12 | 96 / 8 / 4 | 103 / 36 / 18 |
| v3-ce | 168 / 62 / 20 | 100 / 0 / 0 | 141 / 38 / 18 |
| v4-no-level | 188 / 16 / 6 | 116 / 30 / 15 | 113 / 15 / 8 |
| continuous | 141 / 22 / 8 | 151 / 2 / 2 | 175 / 24 / 6 |

## Reproduce

Run from the checkout with the dev and torch extras. Use a fresh directory.
Only aggregate results are published. The report rejects incompatible
split digests, seeds, case order, devices and training budgets.

```sh
python -m scripts.compare_hybrid --device cuda --folder runs/disjoint --details
python -m scripts.compare_hybrid --folder runs/disjoint --report-only --details
python -m pytest -q tests/test_hybrid_splits.py tests/test_hybrid_bench.py tests/test_hybrid_policy_delivery.py
```

Manifest SHA-256 for all partitions in replay order is
`b550abe96d6bfe338266e61241c1164a15b81ab5ffd1779014affca60d9bdf9b`.
