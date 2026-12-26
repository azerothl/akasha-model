# Linked decisions, multilingual turns and time-aware NCM

**Keep V0 configured and keep the host veto.** The new linked heads
solve 360 of 1,200 attempts. Adding a specialized NCM or adaptive fusion
brings that to 361. The extra correct answer does not establish a relay
advantage. All challengers meet the latency limit. None meets the joint
Brier limit or certifies any answer at 5% risk.

## GPU comparison

RTX 4080 SUPER, PyTorch 2.11.0+cu128, CUDA Graphs, single requests, rotating
order, 32 warmups and CPU readback. The [official data](https://huggingface.co/datasets/LocalLLaMA/typed-decisions)
retain the same 1,000 training, 100 calibration, 100 risk and 400 test cases.
Seeds 17, 29 and 41 repeat the same dossiers. Exact requires all five answers
to match teacher labels. Field accuracy uses 6,000 answers. Both precede
abstention. The first four rows rerun the default and [previous controls](blend-results.md).

| Policy | Exact | Exact % | Field % | Joint Brier | Live 1 | Live 2 | Raw | Noise | Shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 51 | 4.25 | 47.73 | 0.0390 | 0.678 | 0.812 | 3.220 | 52 | 0 |
| Specialized route | 330 | 27.50 | 71.33 | 0.1795 | 0.560 | 0.667 | 0.699 | 330 | 55 |
| Four heads | 318 | 26.50 | 73.65 | 0.1856 | 0.431 | 0.565 | 0.524 | 318 | 72 |
| Adaptive fusion | 328 | 27.33 | 73.85 | 0.1817 | 0.826 | 0.992 | 1.159 | 328 | 62 |
| Linked heads | 360 | 30.00 | 73.05 | 0.1837 | 0.499 | 0.639 | 0.582 | 360 | 48 |
| Linked + specialist | 361 | 30.08 | 73.42 | 0.1856 | 0.658 | 0.860 | 0.837 | 361 | 48 |
| Linked + adaptive | 361 | 30.08 | 73.15 | 0.1861 | 0.791 | 0.853 | 0.916 | 361 | 48 |
| Early selection | 359 | 29.92 | 73.30 | 0.1836 | 0.639 | 0.816 | 0.742 | 359 | 48 |

Latency columns give the mean of per-seed p95 in milliseconds. Both live
replays start with base tensors available and include preparation, routing,
inference, calibration and output masks. Raw starts with an unlabeled parsed
record. All scores and decisions matched the prepared path within tolerance.
Noise adds metadata to 1,200 evaluations. Shift uses 96 separate authored
stress cases per seed. The new heads lose seven exact answers against the
previous specialist and 24 against the four previous heads on those 288 attempts.

## 1. Specialized routing and transfer

**Model.** Each workflow has a separate readout. It expands 64 evidence
features to 96 using first and follow-up customer messages, invoice amounts
and deadlines, trace duration and error counts, or incident privilege and
change-window interactions. Training combines tuple likelihood, marginal
labels and soft targets with regularization. Five unary potentials and ten
pair potentials fold into a single matrix for inference. These linked heads
can operate without a forecast.

The specialist adds logits from the rebuilt 344k on traces and the historical
compact on incidents. The alternative adds the previous adaptive fusion of
the evidence head, compact and shared 344k at depth zero and three. Five
held folds of the training data set the residual scale by penalized log loss
over 0, 0.05, 0.1, 0.2, 0.35, 0.5 and 0.75. The historical compact uses a
held proxy for this fit. Upstream folds share training examples, so these
are approximate out-of-fold estimates. Serving uses the original aligned
models. A zero scale skips the relay. The specialist runs 500 times and
adaptive fusion runs 300 times. Early selection learns a penalized utility
regression before invoking a graph. It chooses the heads alone 973 times,
the specialist 222 times and adaptive fusion five times.

| Policy | Traces | Incidents | Support | Invoices | Base joint Brier | Field Brier | Best risk bound % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0 | 14 | 2 | 35 | 0.0390 | 0.2293 | 98.09 |
| Specialized route | 85 | 62 | 60 | 123 | 0.1795 | 0.1778 | 46.91 |
| Four heads | 78 | 57 | 60 | 123 | 0.1856 | 0.1683 | 54.53 |
| Adaptive fusion | 81 | 64 | 60 | 123 | 0.1817 | 0.1653 | 56.63 |
| Linked heads | 93 | 69 | 66 | 132 | 0.1921 | 0.1643 | 55.82 |
| Linked + specialist | 95 | 68 | 66 | 132 | 0.1919 | 0.1638 | 55.82 |
| Linked + adaptive | 94 | 69 | 66 | 132 | 0.1918 | 0.1644 | 55.82 |
| Early selection | 94 | 67 | 66 | 132 | 0.1909 | 0.1636 | 55.82 |

Each workflow has 300 attempts. Against the previous specialized route,
linked + specialist gains 29 correct trace actions and 31 correct incident
severity answers. It loses 18 each on churn, human intervention and duplicate
detection. The joint improvement is 25.83 percentage points over V0 (paired
95% interval +21.50 to +30.25), 2.58 over the previous specialist (−1.42
to +6.50) and 0.08 over linked heads alone (−0.42 to +0.67). The intervals
use 10,000 resamples within workflows, averaging seeds per dossier first.
Repeated exploration of the same official test and multiple comparisons
limit these estimates. The new features and pair potentials changed together.

### Independent scenarios and alerts

The frozen service uses the same decision options as the official tasks.
[AgentFailureBench](https://huggingface.co/datasets/fahadhafeezofficial/agent-failure-bench)
provides the task, constraints, tool names, statuses, step count and error
count. Neither the final answer nor failure annotations are inputs.
Success is compared with task completion. For [synthetic SOC alerts](https://huggingface.co/datasets/alirezaaminzadeh/soc-analytics-alerts-synthetic),
compare a true-positive prediction with the complement of the false-positive
flag. Only rule name, category, source, supplied severity and asset criticality
enter the alert projection. No response times or analyst or asset IDs enter.
These are partial correspondences across schemas. The two trace splits
contain 1,000 scenarios each and the alert test contains 1,027 cases.

| Policy | Traces % | Balanced % | Hard % | Balanced % | Alerts % | Balanced % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 54.80 | 50.00 | 75.80 | 50.00 | 61.44 | 50.00 |
| Specialized route | 65.53 | 62.79 | 77.80 | 62.95 | 53.20 | 51.36 |
| Four heads | 57.30 | 52.78 | 78.80 | 56.62 | 61.44 | 50.00 |
| Adaptive fusion | 76.23 | 75.23 | 82.40 | 77.28 | 61.44 | 50.00 |
| Linked heads | 60.00 | 56.14 | 76.40 | 56.72 | 61.44 | 50.00 |
| Linked + specialist | 61.77 | 58.15 | 77.47 | 59.12 | 61.44 | 50.00 |
| Linked + adaptive | 60.07 | 56.21 | 76.47 | 56.86 | 61.44 | 50.00 |
| Early selection | 61.60 | 57.99 | 77.33 | 58.98 | 61.44 | 50.00 |

Balanced accuracy averages sensitivity and specificity. The previous
adaptive fusion transfers best on both trace splits. Most policies predict
every alert positive. Missing history and unfamiliar rule names limit this
comparison.

**Decision disagreements.** In a separate frozen run, check whether a
stop action coincides with a constraint violation and whether predicted
severity of at least high coincides with a high or critical alert after
removing severity from the input. The first is an association check.
The source supplies no adjudicated choice among the four official actions.
Alert severity is also a proxy for the official impact score. Counts pool
three seeds, with 258 and 453 violation instances and 810 high or critical
alert instances. The paired counts show newly correct and newly incorrect
severity decisions relative to the previous specialized route.

| Policy | Violations caught / stops | Balanced % | Hard caught / stops | Balanced % | High caught / high calls | Balanced % | Severity gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0/0 | 50.00 | 0/0 | 50.00 | 810/3081 | 50.00 | 350/958 |
| Specialized route | 3/50 | 49.72 | 6/35 | 50.09 | 460/1773 | 49.49 | 0/0 |
| Four heads | 0/0 | 50.00 | 0/0 | 50.00 | 309/1191 | 49.66 | 544/264 |
| Adaptive fusion | 0/0 | 50.00 | 0/0 | 50.00 | 328/1262 | 49.68 | 557/310 |
| Linked heads | 0/0 | 50.00 | 0/0 | 50.00 | 324/1248 | 49.66 | 515/262 |
| Linked + specialist | 0/0 | 50.00 | 0/0 | 50.00 | 319/1229 | 49.66 | 516/254 |
| Linked + adaptive | 0/0 | 50.00 | 0/0 | 50.00 | 324/1248 | 49.66 | 515/262 |
| Early selection | 0/0 | 50.00 | 0/0 | 50.00 | 324/1248 | 49.66 | 515/262 |

The new heads never stop these traces. The old specialist stops only
three of 258 violation instances on the standard split. The new specialist
gets 262 more severity labels right in aggregate, yet balanced accuracy
remains near chance. No policy demonstrates reliable transfer on either
check.

### Fresh readouts on frozen representations

Train new five-flag classifiers on each source, reporting exact agreement.
Trace targets cover tool selection, arguments, constraints, completion and
the final answer. The encoder observes tool names and statuses in the middle
segment. Preserve published scenario splits, reject duplicate scenario IDs
and divide validation by scenario hash. The two tests share the same fit.
Alert targets cover non-false-positive status, escalation and three processing
times above 15, 30 and 120 in source units. Split chronologically at May 10,
May 25 and June 10, 2025. Repeated assets and synthetic templates may remain.
Facts uses only observable features. History adds the encoded segments.
Future also adds a three-step latent prediction of subsequent context.

| Source | Fit / cal / risk / test | Facts % | Compact history % | Compact future % | 344k history % | 344k future % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Traces test | 8000 / 525 / 475 / 1000 | 49.60 | 60.73 | 60.90 | 60.10 | 60.30 |
| Traces hard | 8000 / 525 / 475 / 1000 | 32.10 | 45.20 | 45.27 | 44.17 | 44.40 |
| Incidents | 2145 / 799 / 829 / 1027 | 18.11 | 27.56 | 27.33 | 32.75 | 32.91 |

Most of the gain comes from the context encoder. Adding the forecast changes
exact accuracy by less than 0.3 points in either direction. No test case
passes the separate risk screen over 39 evaluations and six thresholds.

## 2. Consecutive speakers and multilingual decisions

The new decoder estimates continuation from the two adjacent messages
using length, punctuation, casing and lexical overlap. The logistic
transition score enters Viterbi decoding alongside the text-based speaker
model. Explicit roles remain fixed. Ambiguous timestamps are rejected.
Training adds one randomly split message to a copy of each eligible
conversation. The held test uses a different seed. Roles are hidden and
timestamps preserve the original order under reversal or shuffling.

Training uses the official support training set, [paired ES and PT](https://huggingface.co/datasets/telepatia-ai/typed-decisions-pt-es),
the training split of [Brazilian customer service](https://huggingface.co/datasets/RichardSakaguchiMS/brazilian-customer-service-conversations)
and spoken turns from round 6 of [Front Desk Dialogues](https://huggingface.co/datasets/Rcarvalo/front-desk-dialogues).
French rounds 7 and 8 and the Brazilian test retain unseen normalized
threads. The aligned test translations repeat the same official cases.
Counts below compare the previous decoder with the new one. The last
column counts correctly located final customer messages after splitting.

| Data | Threads | All roles, original | All roles, split | Last customer, split |
| --- | ---: | ---: | ---: | ---: |
| French | 1,878 | 1,608 → 1,868 | 12 → 1,794 | 57 → 1,841 |
| Brazilian Portuguese | 95 | 95 → 95 | 71 → 92 | 83 → 93 |
| Spanish aligned | 100 | 100 → 100 | 33 → 97 | 45 → 97 |
| Portuguese aligned | 100 | 100 → 99 | 34 → 96 | 46 → 97 |

All original threads here alternate roles. Splitting a message creates
an artificial continuation, often detectable by punctuation. On Spanish
group messages from [SupportBench](https://huggingface.co/datasets/pavelshpagin/SupportBench),
the model learns from drones_es and tests on impresion3d_es. Only adjacent
pairs with text, known senders and distinct timestamps count. Sender IDs
supply labels only. The new transition classifier detects 1,070 of 1,810
repeats and 943 of 1,732 switches. Balanced accuracy rises from 50.00%
to 56.78%. Natural author changes remain difficult. This task measures
author continuity, while the support model estimates customer and agent roles.

**Decision check, seed 17.** A separate offline fit projects the new
English cues through the paired language model and fits the linked head on
English, Spanish and Portuguese training siblings. The shared mixture chosen
by calibration log loss gives equal weight to projected and refitted scores.
The offline diagnostic uses aligned unversioned threads only.

| Exact of 100 original threads | Previous head | Projected | Refit | Mixture |
| --- | ---: | ---: | ---: | ---: |
| Spanish | 19 | 13 | 19 | 17 |
| Portuguese | 25 | 19 | 22 | 22 |

An opt-in GPU fallback for tagged ES and PT uses the previous multilingual
head with new transitions. On split, shuffled and masked threads, exact
answers go from 18 to 18 in Spanish and 17 to 23 in Portuguese. Decisions
that change relative to explicit roles on the same split threads fall from
41 to 2 and from 44 to 3. The host still withholds every field. The auxiliary
sources lack independent human judgments for the five official questions,
including French. This prevents a multilingual qualification.

## 3. Timing and future context

Use [the same event logs, outcome definitions and chronological boundaries](blend-results.md).
An event-index prediction observes the fourth loan event or third event
elsewhere, including all ties. A second experiment observes each case 48
hours after its first event, even when no further event occurs. These views
overlap. Within a view, each case contributes at most one observation and
its entire prediction window must fit in the partition. Five flags summarize
the next seven days for loans and 14 days otherwise.

Frozen compact and 344k encoders represent three observed activity pairs.
The latent path forecasts three future contexts. Feedback maps each forecast
to a training-only bank of up to 256 future activity pairs using centered E5
vectors, then feeds the matched pair back for the next horizon. The adaptive
readout learns how much feedback to use from training outcomes. Timed versions
supply elapsed time, event count, UTC hour, weekday, log gaps, simultaneous
events and long pauses to the readout and adaptive gate. Forecasts themselves
still come from observed text. No future timestamp enters the features.

The two prefix columns count distinct test representations before encoding.
All accuracy columns require all five flags correct and average three seeds.

| Process | View | Parent | Test | Text prefixes | Timed prefixes | History % | Adaptive % | Timed history % | Timed latent % | Timed adaptive % |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| loans | event | compact | 1493 | 11 | 1493 | 70.75 | 70.86 | 70.77 | 70.82 | 70.82 |
| loans | event | 344k | 1493 | 11 | 1493 | 70.86 | 70.86 | 70.84 | 70.82 | 70.80 |
| loans | 48h | compact | 1894 | 82 | 1894 | 74.89 | 75.03 | 75.59 | 75.52 | 75.73 |
| loans | 48h | 344k | 1894 | 82 | 1894 | 74.85 | 74.89 | 75.64 | 75.66 | 75.77 |
| payments | event | compact | 1477 | 5 | 1477 | 50.89 | 50.89 | 60.51 | 60.48 | 60.62 |
| payments | event | 344k | 1477 | 5 | 1477 | 51.03 | 51.05 | 60.75 | 60.89 | 60.89 |
| payments | 48h | compact | 1514 | 25 | 1514 | 45.22 | 45.44 | 59.49 | 59.93 | 60.33 |
| payments | 48h | 344k | 1514 | 25 | 1514 | 44.85 | 45.11 | 59.71 | 60.70 | 59.36 |
| domestic | event | compact | 2148 | 5 | 2148 | 56.15 | 56.52 | 62.15 | 62.66 | 62.68 |
| domestic | event | 344k | 2148 | 5 | 2148 | 56.15 | 56.52 | 62.23 | 62.66 | 62.63 |
| domestic | 48h | compact | 2182 | 25 | 2175 | 48.69 | 48.96 | 64.28 | 64.53 | 64.97 |
| domestic | 48h | 344k | 2182 | 25 | 2175 | 48.61 | 48.99 | 64.57 | 64.63 | 64.62 |
| travel | event | compact | 553 | 10 | 528 | 48.95 | 49.37 | 51.42 | 51.24 | 51.12 |
| travel | event | 344k | 553 | 10 | 528 | 48.95 | 49.19 | 51.18 | 51.36 | 51.42 |
| travel | 48h | compact | 553 | 39 | 501 | 40.57 | 39.60 | 44.00 | 43.64 | 43.76 |
| travel | 48h | 344k | 553 | 39 | 501 | 39.60 | 39.48 | 43.94 | 44.06 | 43.82 |

At the event index, adding time raises 344k adaptive accuracy by 9.84 points
for payments and 6.11 for domestic declarations. Timed history alone recovers
most of both improvements. At 48 hours, the fixed latent path beats adaptive
feedback on payments by 1.34 points. The evidence supports keeping timing
features and a fixed-depth control.

## 4. Frozen risk and temporal drift

**Official gate.** Both live replays must stay within twice V0. Joint Brier
must stay within 0.0100 of V0, giving a ceiling of 0.0490. The best
challenger scores 0.1795. This score measures prediction of complete agreement.
The low frequency of exact answers helps V0 on this metric. Field Brier
improves from 0.2293 to 0.1636 for early selection. For the new heads,
the base joint column uses the previous 32-pattern calibrator. A fixed
50/50 blend with the winning tuple probability redistributes residual mass
among error patterns proportionally. This lowers joint Brier from 0.1919
to 0.1856 for linked + specialist. The controls retain their original
calibrators.

The best risk bound column is the lowest pooled upper error bound across
seeds and four thresholds (0, 0.1, 0.25, 0.5), adjusted across thresholds
per frozen predictor. No official case or partial answer qualifies for
any model. Precision after abstention is undefined. With a further correction
across four workflows, 25 risk dossiers per workflow are insufficient even
with zero errors. At least 113 selected cases with zero errors are needed
per workflow for a 5% bound under this rule.

**Temporal audit.** Fit a temperature on calibration, freeze predictions,
then pick a risk threshold from 0.50, 0.75, 0.90, 0.95, 0.975 and 0.99.
The risk calculation adjusts for all six thresholds and 240 evaluations
across processes, views, parents, seeds and variants. Evaluate once on
the later time partition. The table shows timed adaptive 344k joint Brier
by period, averaged over seeds. Accepted and wrong counts are per seed,
in order 17, 29 and 41.

| Process | View | Fit / cal / risk / test | Risk Brier | First half | Second half | Test Brier | Accepted | Wrong |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| loans | event | 3507 / 1222 / 1639 / 1493 | 0.1417 | 0.1542 | 0.1693 | 0.1617 | 605/604/605 | 25/24/25 |
| loans | 48h | 4595 / 1590 / 1984 / 1894 | 0.1006 | 0.1096 | 0.1073 | 0.1084 | 1067/1080/1061 | 15/21/15 |
| payments | event | 3141 / 737 / 473 / 1477 | 0.2324 | 0.2263 | 0.2289 | 0.2276 | 0/0/0 | 0/0/0 |
| payments | 48h | 3177 / 806 / 527 / 1514 | 0.2113 | 0.2086 | 0.2091 | 0.2088 | 0/0/0 | 0/0/0 |
| domestic | event | 5080 / 1378 / 519 / 2148 | 0.2286 | 0.2185 | 0.2191 | 0.2188 | 0/0/0 | 0/0/0 |
| domestic | 48h | 5180 / 1414 / 599 / 2182 | 0.2018 | 0.2002 | 0.1992 | 0.1997 | 0/0/0 | 0/0/0 |
| travel | event | 3964 / 659 / 481 / 553 | 0.1701 | 0.1930 | 0.2676 | 0.2304 | 0/0/0 | 0/0/0 |
| travel | 48h | 4016 / 679 / 522 / 553 | 0.1989 | 0.2203 | 0.2349 | 0.2276 | 0/0/0 | 0/0/0 |

Only loans have coverage. The next table inspects this selection for the
two timed adaptive models. Positive means at least one of the five flags
is true. The later one-sided 95% upper bounds are unadjusted diagnostics
per seed, calculated after the threshold was frozen.

| Loan view | Parent | Accepted | Actual positive among accepted | Predicted positive among accepted | Wrong | Later upper bound % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| event | compact | 605 / 605 / 605 | 339 / 339 / 339 | 339 / 339 / 339 | 25 / 25 / 25 | 5.72 / 5.72 / 5.72 |
| event | 344k | 605 / 604 / 605 | 339 / 338 / 339 | 339 / 338 / 339 | 25 / 24 / 25 | 5.72 / 5.54 / 5.72 |
| 48h | compact | 1080 / 1070 / 1071 | 23 / 17 / 21 | 3 / 2 / 3 | 22 / 16 / 20 | 2.90 / 2.26 / 2.70 |
| 48h | 344k | 1067 / 1080 / 1061 | 16 / 22 / 15 | 2 / 3 / 2 | 15 / 21 / 15 | 2.16 / 2.79 / 2.17 |

At the event index, the later upper bound exceeds 5%. At 48 hours, 502 of
1,894 test cases have a positive flag. The 344k predicts a positive flag on
only two or three accepted cases. At seed 17, untimed 344k history already accepts 1,030
all-negative cases without errors. A low aggregate error rate here provides
little evidence for handling active cases. Travel also shows substantial
calibration drift. These independent outcomes never add to official coverage.

## Next priorities

1. Give the trace and alert router explicit signals for missing evidence
   and unfamiliar rules. Compare the previous adaptive fusion on traces
   against linked heads on held domains with adjudicated actions and impact.
2. Collect naturally consecutive messages with independent French, Spanish
   and Portuguese judgments on all five questions. Measure both full-thread
   recovery and downstream errors.
3. Learn to predict active future cases at a fixed observation time. Compare
   timed history, fixed latent and adaptive feedback at matched positive
   coverage, including cases with no subsequent activity.
4. Freeze the candidate before collecting more chronological risk and test
   cases per workflow. Monitor positive coverage, drift and separate joint
   and field calibration, retaining the host veto.

## Reproduction

Prepare [the previous data and checkpoints](blend-results.md#reproduction),
including held folds and E5. Use pyarrow and requests, set PYTHONPATH to the
repository and OMP_NUM_THREADS to 2. Run one CUDA job at a time. The public
sources added here have pinned revisions and SHA-256 checks. Keep data,
weights and raw logs in ignored local storage.

```sh
python scripts/stride_data.py
python scripts/stride_fit.py data/typed_decisions
python scripts/stride_official.py data/typed_decisions > runs/stride/official.txt
python scripts/stride_official.py data/typed_decisions --replay > runs/stride/replay.txt
python scripts/stride_official.py data/typed_decisions --replay > runs/stride/repeat.txt
python scripts/stride_official.py --report
python scripts/stride_audit.py data/typed_decisions
python scripts/stride_transfer.py data/typed_decisions
python scripts/stride_transfer.py data/typed_decisions --decisions
python scripts/stride_time.py data/typed_decisions
python scripts/stride_language.py data/typed_decisions
python scripts/stride_local.py data/typed_decisions
pytest -q tests/test_stride.py tests/test_stride_data.py
```
