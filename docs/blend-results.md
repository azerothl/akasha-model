# Specialized NCM relays and feedback trained on outcomes

**Keep V0 configured and keep the host veto.** The best experimental
policy gets 330 complete answers in 1,200 attempts, up from 51 for V0.
None of the eight policies certifies a single decision or partial answer
under the official risk rule. The data support further testing of the
specialized route. They do not support automatic execution.

## GPU comparison

RTX 4080 SUPER, PyTorch 2.11.0+cu128, CUDA Graphs, single requests, rotating
order, 32 warmups and CPU readback. The [official data](https://huggingface.co/datasets/LocalLLaMA/typed-decisions)
retain the same 1,000 training, 100 calibration, 100 risk and 400 test cases.
Seeds 17, 29 and 41 repeat the same test dossiers. Exact requires all five
answers to agree with teacher labels. Field accuracy uses 6,000 answers.
Both are before abstention.

| Policy | Exact | Exact % | Field % | Joint Brier | Live 1 | Live 2 | Raw | Noise | Shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 51 | 4.25 | 47.73 | 0.0390 | 0.947 | 0.919 | 3.951 | 52 | 0 |
| Head + historical compact | 321 | 26.75 | 70.35 | 0.1753 | 0.637 | 0.616 | 0.774 | 321 | 56 |
| Head + rebuilt 344k | 319 | 26.58 | 71.63 | 0.1769 | 0.830 | 0.840 | 1.055 | 319 | 55 |
| Specialized | 330 | 27.50 | 71.33 | 0.1795 | 0.759 | 0.743 | 0.853 | 330 | 55 |
| Four evidence heads | 318 | 26.50 | 73.65 | 0.1856 | 0.554 | 0.535 | 0.601 | 318 | 72 |
| Pooled, depth 0 | 328 | 27.33 | 73.85 | 0.1815 | 0.895 | 0.953 | 1.259 | 328 | 61 |
| Pooled, depth 3 | 328 | 27.33 | 73.85 | 0.1816 | 0.961 | 1.015 | 1.399 | 328 | 62 |
| Pooled, adaptive | 328 | 27.33 | 73.85 | 0.1817 | 1.031 | 1.069 | 1.435 | 328 | 62 |

Latency columns give the mean of per-seed p95 in milliseconds. Both live
replays start with base tensors available and include preparation, routing,
inference, calibration and output masks. Raw starts with an unlabeled parsed
record. All scores and decisions matched the prepared path within tolerance.
Noise adds metadata to 1,200 evaluations. Shift uses 96 separate authored
stress cases per seed, 288 attempts. The evidence-only policy wins on that
stress set. V0 gets one more exact match with added metadata.

## 1. Which relay to use

All challengers use the same head on support and invoices, including the
[paired language encoder](bridge-results.md) for tagged Portuguese and
Spanish support. The historical compact is the aligned small model. The
rebuilt 344k uses the previous full fit on 343,940 event windows. The
specialized policy sends traces to the rebuilt 344k and incidents to the
historical compact. This rule came from the previous test breakdown. The
comparison is exploratory and needs a fresh test before selection.

| Policy | Traces | Incidents | Support | Invoices | Uncalibrated joint Brier | Calibrated field Brier | Best risk bound % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0 | 14 | 2 | 35 | 0.0406 | 0.2293 | 98.09 |
| Head + historical compact | 76 | 62 | 60 | 123 | 0.1762 | 0.1797 | 49.42 |
| Head + rebuilt 344k | 85 | 51 | 60 | 123 | 0.2739 | 0.1760 | 44.80 |
| Specialized | 85 | 62 | 60 | 123 | 0.2109 | 0.1778 | 46.91 |
| Four evidence heads | 78 | 57 | 60 | 123 | 0.1693 | 0.1683 | 54.53 |
| Pooled, depth 0 | 81 | 64 | 60 | 123 | 0.1687 | 0.1651 | 56.63 |
| Pooled, depth 3 | 80 | 65 | 60 | 123 | 0.1684 | 0.1653 | 54.53 |
| Pooled, adaptive | 81 | 64 | 60 | 123 | 0.1687 | 0.1653 | 56.63 |

Each workflow column is out of 300. Compared with the compact, the rebuilt
344k changes 161 trace decisions, gaining 24 exact matches and losing 15.
The largest field gain is outcome (+31), while action loses four. On
incidents it changes 224 decisions, gaining 24 and losing 35. It improves
four fields in aggregate but loses seven severity answers. Counting fields
alone obscures how errors are grouped within a case.

The specialized policy gains 23.25 percentage points over V0 (paired 95%
interval +19.17 to +27.42), 0.75 over compact (−0.25 to +1.75) and 0.92
over rebuilt 344k (−0.50 to +2.42). The intervals use 10,000 resamples
within workflows, averaging seeds per dossier first. They do not adjust
for repeated comparisons or previous use of the test set.

**Evidence and fusion.** Two additional regularized field readouts use
observable counts, autonomy, task words, alert rules, privileges, history
and evidence. A lexical correction prevents terms like “unknown” from
also activating “known”. The final table includes a refit after this fix.
The evidence-only variant uses neither relay. The other three pool
nonnegative logit scales for the evidence head and both relays. Fit uses
joint and marginal likelihoods and five training folds. Rebuilt 344k
scores come from the complete held-out fits. The older compact uses
[the historical proxy](repair-results.md) during fitting, then the actual
aligned checkpoint at evaluation. This approximation and shared fold
training data across the two fitting stages limit interpretation of
training estimates. Calibration, risk and test are outside those fits.

Only the rebuilt branch changes depth. The compact always retains its
three forecast steps. Depth 0 omits the rebuilt future. Depth 3 includes
it. Adaptive interpolates their scores with a decision-trained sigmoid
gate. Scales stay fixed. Adaptive shares one encoder pass, prior and
evidence vector across both depths. It still computes two readouts.
Compared with depth 3, it changes four traces and one incident, gaining
one trace and losing one incident. Equal aggregate accuracy and higher
latency give no reason to prefer adaptive depth here.

## 2. Multilingual support and speaker identity

Lexical hints can raise the learned scores after role resolution.
[Aligned translations](https://huggingface.co/datasets/telepatia-ai/typed-decisions-pt-es)
preserve each original target and count only once. The shared support
head is deterministic across seeds. Evaluate it once. The additional
160 cases per language are simulated paraphrases with repeated speakers.
Hidden removes role labels and permutes messages with timestamps retained.

| View | Cases | Base exact | With hints | Hidden base | Hidden with hints | Topic, base → hints |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Portuguese paired | 100 | 25 | 24 | 25 | 24 | 74 → 79 |
| Spanish paired | 100 | 19 | 18 | 19 | 18 | 72 → 74 |
| French simulated | 160 | 2 | 68 | 2 | 43 | 63 → 153 |
| Spanish simulated | 160 | 15 | 82 | 10 | 48 | 150 → 160 |
| Portuguese simulated | 160 | 2 | 30 | 2 | 25 | 92 → 128 |

The hints overlap the simulated vocabulary. They stay optional because
both paired sets lose an exact match despite topic gains. There is no
equivalent independent French five-field set in this evaluation.

A bidirectional GRU learns speaker roles from all observed messages in
[Taskmaster-2](https://huggingface.co/datasets/google-research-datasets/taskmaster2)
hotel dialogues. Training uses hashed words, adjacent word pairs and
surface features for ten epochs with seed 17. Only text and order enter
inference. The existing source selector stays fixed. Flights informed
the follow-up experiment. Restaurant search was held back for the new
comparison. Both domains contain real consecutive turns in staged English
conversations. The offline role probe is separate from the timed service.

| Domain | Dialogues | Turns | Consecutive turns | Role % | Consecutive % | Last customer % | Entire thread % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flights, original | 2,481 | 63,346 | 8,278 | 91.37 | 76.55 | 83.64 | 34.82 |
| Flights, GRU | 2,481 | 63,346 | 8,278 | 92.22 | 84.16 | 88.11 | 34.62 |
| Restaurants, original | 3,276 | 66,205 | 10,428 | 89.74 | 73.38 | 81.84 | 34.65 |
| Restaurants, GRU | 3,276 | 66,205 | 10,428 | 91.39 | 83.28 | 84.04 | 32.48 |

The GRU helps recover the last customer but loses 71 perfect threads on
restaurants. Keep it separate. On [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1),
the original selector recovers 259/263 French, 3,887/3,909 Spanish and
159/164 Brazilian Portuguese threads fully. Use one longest valid
non-synthetic path per tree, exclude deleted messages and deduplicate
texts by thread. These are general conversations. Every retained path
alternates roles, so these results cannot validate repeated customer
turns in any of the three languages.

## 3. Learn feedback from observed business outcomes

Each process supplies one chronological prefix per case. Complete
activity pairs define future contexts. The first prediction selects
a pair from a training-only bank using centered E5 vectors. Its native
embedding enters the next window, replacing the oldest pair. Repeating
this step gives a three-context forecast without access to true future
events. The latent path uses the model's internal transitions. Both
paths pool their three predictions with weights 1, 0.5 and 0.25.
An adaptive gate uses confidence, margin and agreement. It trains jointly
with the 32-pattern decision readout on the five observed outcomes.
The encoders stay frozen. All four policies score every test case.

| Process | Parent | Test | Distinct prefixes | History % | Latent % | Feedback % | Adaptive % | Mean feedback weight |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| loans | compact | 1493 | 11 | 70.75 | 70.86 | 70.86 | 70.86 | 0.29 |
| loans | 344k | 1493 | 11 | 70.86 | 70.86 | 70.86 | 70.86 | 0.78 |
| payments | compact | 1477 | 5 | 50.89 | 50.89 | 50.89 | 50.89 | 0.36 |
| payments | 344k | 1477 | 5 | 51.03 | 51.05 | 51.03 | 51.05 | 0.36 |
| domestic | compact | 2148 | 5 | 56.15 | 56.52 | 56.52 | 56.52 | 0.03 |
| domestic | 344k | 2148 | 5 | 56.15 | 56.52 | 56.15 | 56.52 | 0.03 |
| travel | compact | 553 | 10 | 48.95 | 49.37 | 49.37 | 49.37 | 0.64 |
| travel | 344k | 553 | 10 | 48.95 | 49.19 | 49.19 | 49.19 | 0.62 |

The new [BPI 2012 loan probe](cascade-results.md) observes four completed
events including timestamp ties. It checks for activity within a day,
at least three events, a decline, an offer sent and a cancellation over
the next seven days. The fit starts in October 2011. December, January
and February are calibration, risk and test. Both the start and the end
of the observation window must lie within one period. The source appeared
in earlier forecasting experiments. The five-label target is new.
The other three [processes](dispatch-results.md) keep their third-event
prefixes and 14-day outcomes from 2017–2018. They measure activity within
two days, at least three events, final approval, rejection and payment
handling. Observed events are proxies for outcomes. Missing log entries
may affect them. Repeated prefixes limit how much a new gate can learn.
There is no consistent benefit over fixed latent rollout.

## 4. Calibration, abstention and drift

All challengers pass the latency checks, at most twice V0 on each replay.
The official joint Brier ceiling remains V0 + 0.0100, or 0.0490. The best
challenger reaches 0.1753. The joint target is the correctness of all
five answers. Rare successes make V0's absolute Brier easier to minimize.
Its field Brier is worse than that of every challenger. Retain the
existing rule for this decision.

New policies use the base 32-pattern error model including its calibration
offsets. The rebuilt control retains its previous extra workflow correction
for comparability. The best bound in the workflow table is the lowest
one-sided error bound over seeds and four fixed thresholds on the 100
risk cases, reported as a diagnostic only. Each frozen predictor uses a
Bonferroni correction across thresholds. No policy qualifies at 5%.
With another correction across four workflows, even zero errors on all
25 cases of a workflow gives 20.60% as the upper bound. At least 113
selected cases with no errors are needed per workflow. Precision after
abstention is undefined at zero coverage.

The process and support probes use temperature fitting on calibration
only. Six thresholds (0.50, 0.75, 0.90, 0.95, 0.975, 0.99) have a separate
Bonferroni budget over 144 slots across sources, seeds, parents and
variants. The following joint Brier scores average the three seeds for
the adaptive 344k. Early and late are halves of the time-ordered test
cohort. Acceptance counts are per seed and agree across seeds.

| Process | Fit / cal / risk / test | Risk Brier | Early | Late | Test Brier | Accepted | Wrong |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| loans | 3507 / 1222 / 1639 / 1493 | 0.1424 | 0.1548 | 0.1732 | 0.1640 | 605 | 25 |
| payments | 3141 / 737 / 473 / 1477 | 0.2529 | 0.2443 | 0.2311 | 0.2377 | 0 | 0 |
| domestic | 5080 / 1378 / 519 / 2148 | 0.2455 | 0.2334 | 0.2248 | 0.2291 | 0 | 0 |
| travel | 3964 / 659 / 481 / 553 | 0.1680 | 0.1862 | 0.2617 | 0.2240 | 0 | 0 |

On loans, 25 of the 605 accepted cases are wrong (4.13%). The unadjusted
one-sided 95% upper bound on this later test is 5.72%. The later cohort
therefore cannot confirm the 5% target. The same selection occurs with
the 344k history-only readout. The travel score degrades substantially
over time. A risk estimate does not carry over automatically to another
period or workflow.

### Additional support probes

[IT tickets](https://huggingface.co/datasets/tasksource/it-support-tickets)
have one seven-class target. Keep the published test allocation and
report only unseen unique normalized texts. The training file supplies
fit, calibration and risk. [Food delivery](https://huggingface.co/datasets/shaked08/food-delivery-support-tickets)
is synthetic. Its five targets are category, urgency, sentiment and two
weak indicators of whether the resolution mentions refunds or credits.
The customer message is the only input. The deterministic hash split
follows exact text deduplication. Paraphrases and templates may remain.
Both probes use new linear readouts of frozen encoders. No decision
passes the risk threshold on either source.

| Data | Parent | Fit / cal / risk / test | History % | Latent % | History Brier | Latent Brier |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| it | compact | 601 / 166 / 184 / 520 | 58.14 | 58.27 | 0.1803 | 0.1798 |
| it | 344k | 601 / 166 / 184 / 520 | 57.24 | 57.63 | 0.1836 | 0.1884 |
| delivery | compact | 5631 / 1054 / 1483 / 1985 | 21.68 | 21.48 | 0.1657 | 0.1647 |
| delivery | 344k | 5631 / 1054 / 1483 / 1985 | 22.70 | 22.10 | 0.1716 | 0.1688 |

These independent tasks do not supply compatible human judgments for
all five official fields. Their counts never increase official coverage.

## Next priorities

1. Retest the specialized route on new traces and incidents. Examine
   severity and action disagreements with independent decision labels.
2. Collect French, Spanish and Portuguese support threads with consecutive
   roles and five independently adjudicated answers. Check entire threads
   alongside the last customer.
3. Add more diverse observed prefixes and elapsed-time features before
   increasing feedback depth. Retain the fixed and history controls.
4. Freeze the risk model before a larger chronological qualification.
   Size samples by accepted cases per workflow and recheck drift on a
   later period. Keep separate joint and field calibration diagnostics.

## Reproduction

Prepare [the previous data and models](bridge-results.md#reproduction),
including the frozen E5 cache and all held folds. Keep the same environment
with pyarrow, requests, PYTHONPATH set to the repository and OMP_NUM_THREADS
set to 2. The public Parquet inputs are revision-pinned and SHA-256 checked.
Only aggregate results belong in version control. Run one CUDA job at a time.

```sh
python scripts/blend_data.py
python scripts/blend_fit.py data/typed_decisions
python scripts/blend_official.py data/typed_decisions > runs/blend/official.txt
python scripts/blend_official.py data/typed_decisions --replay > runs/blend/replay.txt
python scripts/blend_official.py data/typed_decisions --replay > runs/blend/repeat.txt
python scripts/blend_official.py --report
python scripts/blend_audit.py data/typed_decisions
python scripts/blend_roles.py
python scripts/blend_sequence.py
python scripts/blend_outcomes.py data/typed_decisions
python scripts/blend_probes.py data/typed_decisions
pytest -q tests/test_blend.py tests/test_blend_cases.py tests/test_bridge.py tests/test_coadapt.py
```
