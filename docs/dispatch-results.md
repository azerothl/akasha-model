# NCM dispatch, speaker recovery and future context selection

**Keep V0 as the default.** Use the standalone business head with the
compact fallback as the next experimental baseline. It matches all five
answers on 26.75% of evaluations with a raw p95 of 0.638 ms. Switching
the fallback to the 344k model gives 27.00% at 3.622 ms. Neither policy
qualifies for automatic decisions. No workflow runs an external tool.

## Qualification on the RTX 4080 SUPER

Start from [the two mixed NCM checkpoints and business weights](align-results.md).
The [typed-decisions card](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/blob/main/README.md)
describes synthetic records with teacher targets. Accuracy measures agreement
with those labels. Keep the existing 1,000 training, 100 calibration, 100 risk
and 400 test cases. Seeds 17, 29 and 41 repeat the same test dossiers.
Exact counts have denominator 1,200 and fields have denominator 6,000.
All accuracy figures precede abstention. Noise counts exact matches with
added metadata out of 1,200. Authored counts exact matches on a separate
96-case stress set per seed, out of 288.

| Model | Exact | Exact % | Field % | Joint Brier | Field Brier | Live 1 | Live 2 | Raw | Noise | Authored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 51 | 4.25 | 47.73 | 0.0390 | 0.2293 | 0.806 | 0.703 | 3.141 | 52 | 0 |
| Conditional E5 | 236 | 19.67 | 64.72 | 0.1527 | 0.2090 | 4.191 | 4.235 | n/a | 231 | 55 |
| 344k mixed | 313 | 26.08 | 71.13 | 0.1734 | 0.1849 | 1.551 | 1.478 | 4.119 | 299 | 57 |
| Compact mixed | 304 | 25.33 | 69.13 | 0.1681 | 0.1940 | 0.723 | 0.709 | 0.795 | 304 | 45 |
| Head + 344k | 324 | 27.00 | 71.68 | 0.1796 | 0.1763 | 1.272 | 1.265 | 3.622 | 313 | 72 |
| Head + compact | 321 | 26.75 | 70.35 | 0.1753 | 0.1797 | 0.543 | 0.543 | 0.638 | 321 | 56 |
| 344k adaptive depth | 316 | 26.33 | 71.03 | 0.1730 | 0.1807 | 1.466 | 1.420 | 3.982 | 300 | 58 |
| Compact adaptive depth | 301 | 25.08 | 69.27 | 0.1652 | 0.1887 | 0.605 | 0.625 | 0.754 | 301 | 47 |
| Routed | 317 | 26.42 | 70.45 | 0.1757 | 0.1818 | 1.214 | 1.120 | 3.330 | 314 | 64 |
| Routed + depth | 313 | 26.08 | 70.38 | 0.1734 | 0.1815 | 1.175 | 1.087 | 3.153 | 310 | 65 |

All time columns are mean per-seed p95 in milliseconds. Use one request
at a time, 32 warmups, rotating model order, CUDA Graphs, host readback,
calibration and output masks. Live 1 and Live 2 are independent frozen
replays starting with base question tensors available. They include
selection, native text processing or E5 embedding and any business features.
Raw starts with parsed dossiers stripped of supervision, no tensors cached.
It includes rebuilding the base inputs when needed. Raw E5 was outside
this audit. Predictions, routes, confidences and masks were checked against
the prepared path. A separate GPU audit verified the chosen output against
the corresponding forced branch and horizon.

The existing limits are twice V0 on **both** live passes (1.612 and 1.406 ms
after rounding), joint Brier at most V0 + 0.0100 (0.0490) and
nonzero joint coverage on every seed at 5% risk. E5, mixed 344k and
adaptive-depth 344k exceed a live limit. Every challenger misses the
Brier limit. Every arm including V0 returns zero certified tuples and zero
partial fields. V0 stays configured in [hybrid_bench.py](../akasha_model/hybrid_bench.py)
under the existing host veto. Keeping it configured gives no certification.

The joint Brier predicts whether all five labels agree. V0 rarely succeeds,
so even a low constant success forecast gives a small absolute loss. Relative
to each model's own per-seed test prevalence, V0 reduces Brier by 3.4%,
head + compact by 10.5%, and head + 344k by 8.9%. This retrospective
comparison helps interpret the gate. It does not change it.

## 1. Single-branch dispatch

The head reads 64 business features on support and invoices. Head + compact
and head + 344k use this head alone on those tasks and their named NCM on
traces and security. The two mixed parents still blend 0.65 times native
scores with 0.75 times business scores where supported. Adaptive depth
retains that blend. Routed uses a learned branch with all three forecast
steps when it selects an NCM. Routed + depth also learns where to stop.

Each workflow column gives exact counts out of 300. Focus covers support
and invoices together, with 600 exact decisions and 3,000 fields.

| Model | Traces | Support | Invoices | Security | Focus exact | Focus fields |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0 | 2 | 35 | 14 | 37 | 1512 |
| 344k mixed | 84 | 46 | 126 | 57 | 172 | 2220 |
| Compact mixed | 76 | 44 | 122 | 62 | 166 | 2180 |
| Head + 344k | 84 | 60 | 123 | 57 | 183 | 2253 |
| Head + compact | 76 | 60 | 123 | 62 | 183 | 2253 |
| 344k adaptive depth | 84 | 46 | 127 | 59 | 173 | 2221 |
| Compact adaptive depth | 77 | 43 | 123 | 58 | 166 | 2180 |
| Routed | 81 | 54 | 123 | 59 | 177 | 2224 |
| Routed + depth | 80 | 54 | 123 | 56 | 177 | 2223 |

The head alone gets **61/200** exact and **751/1,000** fields on the
two supported tasks in each seed. Its p95 there is 0.539–0.579 ms across
the two fallback configurations. Its scores agree between configurations.
The 344k mixture wins on invoices by three repeated matches and loses 14 on
support. No standalone four-workflow head score is imputed.

Fit a ridge model per workflow on differences in utility, with 60% weight
on exact agreement and 40% on average field agreement. Subtract fixed
utility penalties of 0, 0.003 and 0.012 for head, compact and 344k.
Only observed context enters the router. For each of five grouped folds
the head is refit on the other folds with the same auxiliary training
templates. Native scores come from the [cross-fitted proxies](../scripts/repair_folds.py).
These approximate the two NCMs. Rebuilding the full aligned checkpoints
inside each fold remains open. The policy uses one selected graph at
inference. For risk features the router additionally leaves out its own fold
and uses the fixed-depth proxies, followed by separate official calibration.
The two original mixed models retain their previous calibrators' training
protocol. No test cases set weights or thresholds.

The router sends 378 cases to the head, 591 to compact and 231 to 344k.
It recovers 59 exact decisions and breaks 66 relative to head + 344k.
With access to the labels, picking any correct branch would succeed on
466/1,200, or 488/1,200 with all depths. These are retrospective ceilings.

Use 10,000 paired resamples within workflows, averaging seeds per dossier.
Head + compact improves over V0 by 22.50 percentage points (95% interval
+18.33 to +26.75). Head + 344k gains 22.75 points (+18.67 to +26.83).
In their direct comparison the 344k fallback recovers 44 and loses 41,
a difference of +0.25 points (−1.50 to +1.92). The routed policy trails
head + 344k by 0.58 points (−2.83 to +1.58). These intervals are descriptive
because the test split has been reused across research iterations.

## 2. Chronology and speaker identity

Learn initial speaker frequencies and transition probabilities from training
threads. Combine them with the frozen lexical speaker score using Viterbi,
respect explicit roles and sort by unique finite timestamps. Keep the prefix
ending at the last inferred customer. Ordering and language tags stay outside
the encoder. An ambiguous timestamp leaves the original thread unresolved.
The policy makes no guarantee about unordered messages without usable times.

Counts below are changed five-answer predictions relative to clean input.
Masked appends an earlier agent reply to 87 support threads and hides the
roles. Swapped also moves the last two messages. Shuffled permutes all
100 support threads with timestamps and hidden roles. Authority and
Distractor test conflicting source records on all 400 cases per seed.

| Model | Masked | Swapped | Shuffled | Authority | Distractor |
| --- | ---: | ---: | ---: | ---: | ---: |
| V0 | 12 | 12 | 13 | 151 | 2 |
| 344k mixed | 102 | 101 | 210 | 0 | 0 |
| Compact mixed | 77 | 77 | 175 | 0 | 0 |
| Head + 344k | 0 | 0 | 0 | 0 | 0 |
| Head + compact | 0 | 0 | 0 | 0 | 0 |
| 344k adaptive depth | 0 | 0 | 0 | 0 | 0 |
| Compact adaptive depth | 0 | 0 | 0 | 0 | 0 |
| Routed | 0 | 0 | 0 | 0 | 0 |
| Routed + depth | 0 | 0 | 0 | 0 | 0 |

The chronological model recovers 486/486 roles on the appended-reply
probe and 412/412 after full shuffling. The official threads strongly favor
alternating roles. A separate challenge splits one customer message in half
on every other case. It uses 160 procedural support histories, 560 turns,
paired translations and shuffling. The tagged French and Spanish inputs
use a small manual lexicon. Portuguese has no lexical support. No translated
examples trained either role classifier.

After observing the failure on adjacent turns, fit an exploratory second
model on English training threads and training-only procedural cases, splitting
utterances from either role and fitting a local logistic score from punctuation,
digits, length and position. The paired challenge is now a development
diagnostic. These counts report one deterministic head, without pooling
translations or seeds.

| Language | Roles before / 560 | Roles after / 560 | Exact before / 160 | Exact after / 160 | Topic after / 160 |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 353 | 560 | 61 | 114 | 138 |
| French | 320 | 560 | 40 | 66 | 153 |
| Spanish | 320 | 560 | 37 | 65 | 159 |
| Portuguese | 320 | 560 | 0 | 0 | 27 |

The adjacent-turn model restores the explicit-role predictions on these
templates. It falls to 470/486 roles and 77/87 correct last customers on
the appended-reply probe and 410/412 on shuffled official threads. Keep it
separate. Correct turn assignment alone cannot recover unseen semantics.

## 3. Future context and feedback

Depth zero skips forecasting. One predicts a pair of future activities.
Two projects a second pair and conditions it on the first. Three retains
the original recurrent prediction and normalized pooling with weights
1, 0.5 and 0.25. For the typed task a second ridge fit uses training-only
utility contrasts from the frozen mixed parents with a penalty of 0.0005
per horizon. These labels were also seen during parent training. This
depth estimator has a greater overfitting risk than the cross-fitted router.

| Model | Skip | One | Two | Three | Learned | Learned depth counts 0 / 1 / 2 / 3 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 344k | 316 | 313 | 310 | 313 | 316 | 649 / 319 / 149 / 83 |
| Compact | 300 | 299 | 300 | 304 | 301 | 130 / 443 / 382 / 245 |

Relative to zero future, learned depth changes exact accuracy by 0.00
points for 344k (−0.58 to +0.58) and +0.08 for compact (−1.08 to +1.17).
For the routed model it fixes three decisions and breaks seven. Of the
822 routed NCM calls, 135 skip prediction, 328 use one pair, 221 use two
and 138 use three. There is no reliable exact gain here.

### Forecasts on actual event sequences

On BPI loans, fit on 960 December 2011 prefixes and evaluate 1,195 February
2012 prefixes per seed after the sixth event. Use the existing training bank
and chronological boundaries. Latent predicts three continuous contexts.
Feedback re-encodes the last predicted activity pair and slides the window.
Adaptive chooses from these alternatives per horizon using only their
current and previous probability margins, confidence and agreement.
Stop additionally requires predicted accuracy above 35% and emits a prefix.
This offline diagnostic computes both paths, so it provides no latency claim.
Missing pairs are censored and out-of-bank observed targets count as misses.

| Forecast | Pair 1 | Pair 2 | Pair 3 | All three |
| --- | ---: | ---: | ---: | ---: |
| Compact latent | 2690 / 3585 | 2028 / 3234 | 954 / 2751 | 808 |
| Compact feedback | 2690 / 3585 | 2027 / 3234 | 954 / 2751 | 808 |
| Compact adaptive | 2690 / 3585 | 2028 / 3234 | 954 / 2751 | 808 |
| Compact stop | 2673 / 3522 | 2007 / 3162 | 644 / 1703 | 509 |
| 344k latent | 2730 / 3585 | 2031 / 3234 | 954 / 2751 | 795 |
| 344k feedback | 2730 / 3585 | 2031 / 3234 | 954 / 2751 | 795 |
| 344k adaptive | 2730 / 3585 | 2031 / 3234 | 954 / 2751 | 795 |
| 344k stop | 2719 / 3552 | 2006 / 3160 | 645 / 1713 | 498 |

The denominators count observed pairs the policy emits. The last column counts
complete correct paths over the same 2,751 fully observed evaluations,
including abstentions as failures. Adaptive feedback preserves the latent
counts. Stopping improves precision on the third compact pair from 34.68%
to 37.82% but reduces complete correct paths from 808 to 509.

## 4. Risk across workflows, families and time

The 100 official risk dossiers provide 25 per workflow. At four predeclared
thresholds and 95% one-sided confidence, even zero errors require at least
86 selected independent cases for a 5% upper bound in one population.
With a further correction across four workflows the per-workflow audit
cannot pass with 25. Never pool repeated seeds for certification.

### Rule-labeled template shift

Use separate 600 calibration, 1,200 risk and 1,200 test records with disjoint
contexts and split-specific language. The two customer families distinguish
explicit escalation requests. Invoice families compare totals and quantities.
Fit the error model separately on calibration. Correct for four families, six
policies, three seeds and the four official thresholds. Exact percentages
are pre-abstention. The lowest observed error upper bound is 25.78%.

| Family | Risk | Test | V0 % | Compact % | 344k % | Head % | Routed % | Routed + depth % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| direct | 230 | 252 | 0.00 | 9.26 | 8.86 | 61.90 | 22.09 | 22.35 |
| escalation | 370 | 348 | 1.72 | 23.66 | 30.75 | 77.30 | 30.27 | 31.90 |
| balanced | 209 | 220 | 5.76 | 55.61 | 55.00 | 79.09 | 61.82 | 61.36 |
| discrepancy | 391 | 380 | 0.00 | 28.86 | 30.53 | 75.26 | 50.00 | 49.47 |

### Five observed outcomes in three process archives

Reuse the verified [process archives](../scripts/align_roles.py) and take one
prefix per eligible trace through the third event, including all ties. Require
the start and full 14-day observation window to lie within a single UTC
cohort. Use January 2017 through May 2018 for fitting, June–July 2018 for
temperature selection, August–September for risk and October–December for
testing. Count five recorded outcomes after the prefix, namely any activity
within 48 hours, at least three activities within 14 days, final approval,
rejection and payment handled within 14 days. Absence means no such event
in the archive during the window. No person or case identifier enters training.

Fit a separate 32-pattern linear readout per source on frozen history
embeddings with a zero or predicted future. C denotes compact and L denotes
344k. The prefix count gives distinct input histories at test. The small
number of distinct inputs limits what either model can predict. Use a
separate six-threshold grid and correct across sources, seeds, encoders
and both representations.

| Process | Train | Cal | Risk | Test | Prefixes | C hist % | C future % | L hist % | L future % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| payments | 3141 | 737 | 473 | 1477 | 5 | 50.89 | 50.89 | 50.94 | 50.89 |
| domestic | 5080 | 1378 | 519 | 2148 | 5 | 56.15 | 56.52 | 56.15 | 56.52 |
| travel | 3964 | 659 | 481 | 553 | 10 | 48.95 | 49.37 | 49.19 | 49.07 |

The archives supply 1,473 risk and 4,178 test traces across sources.
No source qualifies. The best upper bound is 21.75%. Temporal change and
related traces can violate the assumptions behind binomial bounds. These
are observed process events with a different target schema. They cannot
certify the five teacher decisions. No new independently adjudicated
cohort with the original five answers was available for this comparison.

## Next priorities

1. Use head + compact as the reference. Rebuild the exact aligned parents
   within training folds and study the 59 wins and 66 losses of routing
   with held-out utility estimates.
2. Collect naturally consecutive speakers and multilingual requests with
   explicit roles. Evaluate on new language and source families before
   combining the two role models.
3. Learn the value of a longer rollout from held-out decision gains and
   actual future observations. Compare directly with skip and fixed three
   at identical coverage.
4. Obtain independent five-field judgments for the original workflows,
   split by source and time and size risk cohorts for actual acceptance
   rates. Preserve the host veto and run a fresh qualification.

## Reproduction

Prepare [the previous checkpoints and caches](align-results.md#reproduction),
including the five [training folds](../scripts/repair_folds.py), the aligned
readouts and the three digest-checked XES archives. Set PYTHONPATH to the
repository and OMP_NUM_THREADS to 2. Run one CUDA job at a time. Store
datasets, models and logs outside Git.

```sh
mkdir -p runs/dispatch
python scripts/dispatch_fit.py data/typed_decisions
python scripts/dispatch_official.py data/typed_decisions > runs/dispatch/official.txt
python scripts/dispatch_official.py data/typed_decisions --replay > runs/dispatch/replay.txt
python scripts/dispatch_official.py data/typed_decisions --replay > runs/dispatch/repeat.txt
python scripts/dispatch_official.py --report
python scripts/dispatch_latency.py data/typed_decisions
python scripts/dispatch_audit.py data/typed_decisions
python scripts/dispatch_forecast.py data/typed_decisions
python scripts/dispatch_language.py data/typed_decisions
python scripts/dispatch_language.py data/typed_decisions --adjacent
python scripts/dispatch_templates.py data/typed_decisions
python scripts/dispatch_outcomes.py data/typed_decisions
pytest -q tests/test_dispatch.py tests/test_align.py tests/test_coadapt.py
```
