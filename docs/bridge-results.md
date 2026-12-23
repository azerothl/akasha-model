# Cross-fitted NCM relays and multilingual support

**Keep V0 configured.** The [historical head + compact](dispatch-results.md)
remains the best starting point for latency experiments. The historical
head + 344k gets the most complete answers. The rebuilt 344k comes close
at much lower raw latency. The strongest new result is the gain from
multilingual features on translated support requests. No candidate passes
the joint risk and calibration requirements.

## GPU comparison

RTX 4080 SUPER, CUDA Graphs, single requests, 32 warmups, rotating order,
host readback and two frozen replays. Use the same 1,000 fit, 100 calibration,
100 risk and 400 test cases from [typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/blob/main/README.md).
The benchmark measures agreement with teacher annotations. Seeds 17, 29
and 41 repeat the 400 held-out cases. They provide 1,200 evaluations and
6,000 individual answers. Accuracy is measured before abstention.

| Policy | Exact | Exact % | Field % | Joint Brier | Live 1 | Live 2 | Raw | Noise | Authored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 51 | 4.25 | 47.73 | 0.0390 | 0.964 | 0.944 | 3.462 | 52 | 0 |
| Head + compact | 321 | 26.75 | 70.35 | 0.1753 | 0.659 | 0.646 | 0.701 | 321 | 56 |
| Head + 344k | 324 | 27.00 | 71.68 | 0.1796 | 1.589 | 1.500 | 3.982 | 313 | 72 |
| Rebuilt compact | 297 | 24.75 | 70.08 | 0.1696 | 0.791 | 0.771 | 0.749 | 297 | 57 |
| Rebuilt 344k | 319 | 26.58 | 71.63 | 0.1769 | 0.861 | 0.810 | 0.880 | 319 | 55 |
| Learned route | 301 | 25.08 | 70.68 | 0.1766 | 0.836 | 0.765 | 0.808 | 301 | 55 |
| Learned route + depth | 299 | 24.92 | 70.60 | 0.1754 | 0.845 | 0.772 | 0.782 | 298 | 56 |
| Rebuilt compact, skip | 295 | 24.58 | 70.08 | 0.1702 | 0.727 | 0.700 | 0.651 | 295 | 57 |
| Conservative route + depth | 301 | 25.08 | 70.87 | 0.1725 | 0.749 | 0.769 | 0.716 | 301 | 56 |

All times are means of per-seed p95 in milliseconds. Live starts with
the base tensors available and includes feature preparation, routing,
inference, calibration and output masks. Raw starts from a parsed,
unlabeled dossier with no prepared tensors. Raw E5 encoding is unnecessary.
Noise counts exact matches with metadata added out of 1,200. Authored
counts exact matches on 96 separate stress cases per seed out of 288.
The raw and prepared results agree. For the historical policies the head
alone handles support and invoices. Compact or 344k handles traces and
security. The rebuilt variants use the same head on those two tasks.

The historical 344k leads the historical compact by 0.25 percentage
points (95% paired interval −1.50 to +1.92). The rebuilt 344k trails
the historical 344k by 0.42 points (−2.08 to +1.25) while reducing raw
p95 from 3.982 to 0.880 ms. The rebuilt compact loses 2.00 points against
the historical compact (−3.75 to −0.25). Intervals use 10,000 resamples
within workflows after averaging seeds per dossier. Repeated evaluation
of the same test split makes these descriptive comparisons.

### Promotion decision

All challengers meet the live p95 limits of twice V0 on both runs. The
absolute joint Brier limit is V0 + 0.0100, or 0.0490. The best challenger
reaches 0.1696. The joint Brier estimates whether all five labels agree.
It is sensitive to the success rate. V0's low absolute loss partly
reflects how rarely it gets all five answers right.

At the unchanged 5% error limit every policy, including V0, abstains on
all official dossiers and returns no certified partial fields. Accepted
precision is undefined. Retaining [the default](../akasha_model/hybrid_bench.py)
leaves the host veto in place. No experiment invokes a tool on a user's behalf.

## 1. Train both relays inside each fold

Historical checkpoints have seen every training label. Keep them intact
as controls. Build an independently reproducible training recipe for
the two aligned native architectures. Every fold trains the same stacks
and objectives used for the final refit, including priors, readers,
numerical features, encoders, latent transitions and decision heads.
This replaces the previous router's proxy predictions. It does not
reconstruct the historical chain of teachers and prior checkpoints.
The rebuilt large relay has a native reader and avoids the historical
base-model pass. The timing improvement includes this change.

- Group identical contexts together in five folds. For each seed train
  five pairs on 800 cases and one pair on all 1,000. Verify the omitted
  indices and one out-of-fold output per dossier. The 18 paired fits
  took about 415 seconds excluding data preparation and service capture.
- Both networks see the same 343,940 process prefixes per fit and the
  same sampled decisions. Predict up to three future pairs of activities
  in continuous space. Alternate depths 0–3 during decision training.
  At mid-training fit both directions of the representation alignment
  using process histories and the current training fold only.
- Fit the business projection inside each fold with its original auxiliary
  scenarios. Estimate all eight native path utilities and the head where
  available. Use 60% exact and 40% field agreement, with penalties of
  0.003 for compact, 0.012 for large and 0.0007 per forecast step.
  A ridge fit estimates utility differences from observable inputs.
  Cross-fit the selector again for risk features. This second step uses
  the first-stage fold predictions, without a fully nested refit.
- Select a branch using its three-step score. Optionally select the
  best predicted depth on that branch. The conservative variant keeps
  the head or compact unless the estimated advantage reaches 0.04.
  Only one selected graph runs in production-style timing.

The learned selector sends 552 evaluations to the head, 390 to compact
and 258 to large. The conservative selector uses the head 583 times.
Neither beats the fixed historical relays. Security is the largest
weakness of the rebuilt compact.

| Policy | Traces | Support | Invoices | Security | Base Brier | Final Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 0 | 2 | 35 | 14 | 0.0390 | 0.0390 |
| Head + compact | 76 | 60 | 123 | 62 | 0.1753 | 0.1753 |
| Head + 344k | 84 | 60 | 123 | 57 | 0.1796 | 0.1796 |
| Rebuilt compact | 72 | 60 | 123 | 42 | 0.1677 | 0.1696 |
| Rebuilt 344k | 85 | 60 | 123 | 51 | 0.1728 | 0.1769 |
| Learned route | 79 | 58 | 118 | 46 | 0.1740 | 0.1766 |
| Learned route + depth | 77 | 59 | 118 | 45 | 0.1732 | 0.1754 |
| Rebuilt compact, skip | 71 | 60 | 123 | 41 | 0.1682 | 0.1702 |
| Conservative route + depth | 76 | 60 | 121 | 44 | 0.1711 | 0.1725 |

Workflow columns are exact counts out of 300. Base Brier for the rebuilt
policies uses a joint 32-pattern error model. Final Brier adds the learned
workflow correction described below. Controls use their existing recipe.

## 2. Complementary Hugging Face data

The [download script](../scripts/bridge_data.py) pins revisions and SHA-256
digests for all 16 required files. The research runs keep source data,
trained weights and logs outside Git. No dataset code is executed.

| Dataset and attribution | Declared license | Use and limits |
| --- | --- | --- |
| [Telepatia PT/ES](https://huggingface.co/datasets/telepatia-ai/typed-decisions-pt-es) | Apache-2.0 | Aligned training views and paired evaluation. Same original dossiers. |
| [luigicfilho, SID](https://huggingface.co/datasets/luigicfilho/sid) | MIT | Five broad support topics derived from an explicit subset of intent labels. Synthetic and augmented. |
| [RichardSakaguchiMS, Brazilian customer service](https://huggingface.co/datasets/RichardSakaguchiMS/brazilian-customer-service-conversations) | Apache-2.0 | Synthetic Portuguese role supervision and independent conversation test. |
| [Google Research, Taskmaster-2](https://huggingface.co/datasets/google-research-datasets/taskmaster2) | CC BY 4.0 | Use utterances and role labels from hotels and food ordering. Strip identifiers. |
| [m-lagnajit, calibrated typed decisions](https://huggingface.co/datasets/m-lagnajit/calibrated-typed-decisions) | CC BY 4.0 with source-specific terms | Six human-labeled single-decision sources for an independent risk experiment. |

### Paired support evidence

Match each translation to its original ID, workflow, role sequence and
probability distribution. Keep the original question schemas and labels.
Each language had two 50/50 ties resolved differently in the downloaded
data, one in training and one in test. Keep the English tie break.
The 3,200 translations add **zero independent risk dossiers**. No exact
context or normalized whole message overlapped between the 1,000-case
training subset and the remaining 600 cases within each language.

Train a hashed word and character encoder to recover the English business
cues from 2,634 paired customer texts, including joined histories. Train
five auxiliary topic logits on 13,750 SID requests balanced by topic and
language. The first five features mix 70% predicted cues with 30% topic
probabilities. The historical locale variant applies these weights only
to tagged Portuguese and Spanish support cases. English behavior is
unchanged. All PT and ES results use translated states with the original
ordered decision schema. No translation service runs during inference.

| Policy | PT exact % | PT field % | PT support % | ES exact % | ES field % | ES support % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.17 | 46.80 | 0.67 | 4.00 | 47.77 | 0.67 |
| Head + compact | 18.75 | 59.82 | 2.00 | 19.25 | 59.82 | 2.00 |
| Head + 344k | 19.33 | 62.32 | 2.00 | 20.00 | 61.65 | 2.00 |
| Head + compact + locale | 24.50 | 66.92 | 25.00 | 23.50 | 66.22 | 19.00 |
| Head + 344k + locale | 25.08 | 69.42 | 25.00 | 24.25 | 68.05 | 19.00 |
| Rebuilt compact | 23.67 | 67.80 | 25.00 | 21.92 | 66.48 | 19.00 |
| Learned route + depth | 23.92 | 68.55 | 24.67 | 21.67 | 67.17 | 18.67 |
| Conservative route + depth | 23.75 | 68.30 | 24.67 | 22.08 | 67.22 | 18.67 |

Each language column covers the same original 400 cases repeated three
times. Support percentages refer to 100 cases repeated three times.
The standalone head is deterministic. With the new evidence it gets 25
Portuguese and 19 Spanish dossiers correct instead of two in either
language. Disabling only the SID topic contribution gives 23 and 21.
Consequently the benefit of SID alone is mixed. The full language gain
cannot be attributed solely to the auxiliary intents.

The auxiliary classifier gets 2,521/2,524 normalized unseen SID test
utterances correct on the five selected topics. This is a restricted
synthetic task with related templates. On the [earlier challenge](dispatch-results.md)
with adjacent customer messages, the new projection gets only 2/160
French, 15/160 Spanish and 2/160 Portuguese complete decisions with
explicit roles. French has no paired five-field training here. Keep this
projection opt-in. The previous lexical path remains available.

### Who spoke last?

Use English, Spanish and Portuguese support messages plus 755 Brazilian
training conversations to estimate speaker scores and transitions.
Sort by timestamp before decoding masked roles. All 412 translated roles
in each official test language are recovered after shuffling. The Brazilian
test has 95 conversations and no adjacent same-speaker turns.

For a harder probe train a second role model on 2,357 hotel conversations
and the English support training subset. Hold out the entire food-ordering
domain. Its 1,050 conversations contain 723 with consecutive turns from
one speaker. After observing the transfer tradeoff, fit a separate source
selector on training conversations. It uses the union of hashed text
features, independent of input order. This exploratory selector is outside
the timed decision graphs.

| Test and model | Turns | Repeated | Last customer | Complete |
| --- | ---: | ---: | ---: | ---: |
| orders paired | 8310 / 13953 | 899 / 1663 | 504 / 1050 | 177 |
| orders hotels | 12743 / 13953 | 1199 / 1663 | 869 / 1050 | 482 |
| orders routed | 12719 / 13953 | 1199 / 1663 | 866 / 1050 | 482 |
| official paired | 412 / 412 | n/a | 100 / 100 | 100 |
| official hotels | 384 / 412 | n/a | 90 / 100 | 81 |
| official routed | 412 / 412 | n/a | 100 / 100 | 100 |
| pt paired | 746 / 746 | n/a | 95 / 95 | 95 |
| pt hotels | 394 / 746 | n/a | 39 / 95 | 6 |
| pt routed | 746 / 746 | n/a | 95 / 95 | 95 |

Repeated counts the turns immediately following the same speaker.
Last customer scores the index of the last request. Complete requires
every role to be correct. The selector keeps both support controls intact
and recovers 866 last customers in food ordering, up from 504. The hotel
model alone gets 869 but fails on Portuguese. A fresh domain is needed
to validate the selector.

## 3. Learn when the future helps

Hold each learned branch choice fixed and force the forecast depth.
Zero gives 294 exact decisions, three gives 301, and learned depth gives
299. The adaptive path fixes seven and breaks two relative to zero. It
fixes two and breaks four relative to three. Of 648 NCM calls, 269
skip prediction, 147 use one pair, 163 use two and 69 use three.
The fixed compact comparison gives 297 with the future and 295 without
it (+0.17 points, paired interval −0.25 to +0.67).

### Transfer to observed future events

Reuse [the chronological loans protocol](dispatch-results.md) with
960 calibration prefixes and 1,195 test prefixes per seed. Predict
three successive pairs of activities. Latent uses the continuous
trajectory. Feedback encodes the previous predicted pair into the next
prefix. Adaptive uses confidence, margin and agreement up to that step
to choose between them. Stop additionally abstains below 35% estimated
accuracy. The transfer experiment computes both paths offline.

| Forecast | Pair 1 | Pair 2 | Pair 3 | All three |
| --- | ---: | ---: | ---: | ---: |
| Compact latent | 2701 / 3585 | 2032 / 3234 | 904 / 2751 | 690 |
| Compact feedback | 2701 / 3585 | 2032 / 3234 | 954 / 2751 | 805 |
| Compact adaptive | 2701 / 3585 | 2033 / 3234 | 954 / 2751 | 805 |
| Compact stop | 2688 / 3530 | 2004 / 3146 | 643 / 1712 | 506 |
| 344k latent | 2704 / 3585 | 1918 / 3234 | 889 / 2751 | 596 |
| 344k feedback | 2704 / 3585 | 1799 / 3234 | 944 / 2751 | 717 |
| 344k adaptive | 2704 / 3585 | 2029 / 3234 | 948 / 2751 | 789 |
| 344k stop | 2699 / 3551 | 2003 / 3145 | 645 / 1716 | 508 |

Each fraction counts correct emitted pairs over emitted pairs with an
observed target. Complete paths use the same 2,751 evaluations with
all three targets. Adaptive feedback raises the rebuilt large model
from 596 to 789 and compact from 690 to 805. The previous compact
already reached 808 with its latent forecast. Stopping improves precision
on the third emitted pair while losing complete paths. No gain in the
typed decisions follows automatically from this transfer result.

## 4. Estimate error risk by workflow and source

Train a correlated error distribution using out-of-fold decisions.
Fit a global and regularized per-workflow log-odds correction to the
probability of zero errors on the 100 calibration cases. Normalize the
32 patterns again so field marginals and the joint score remain coherent.
This extra correction **worsens Brier for every rebuilt policy** in the
workflow table. Retain the uncorrected model as the next control.

For each frozen policy, apply the exact one-sided binomial bound on
the existing four-threshold grid to the separate 100 risk cases.
An additional workflow audit corrects across the four groups. With only
25 cases each, no group can certify 5% error even with perfect observed
answers. At 95% confidence with four thresholds and four groups, at
least 113 selected cases with zero errors are needed per group.

### Human decisions, independent of the official split

Use only the six source datasets in the train, validation and test
partitions of the [calibration dataset](https://huggingface.co/datasets/m-lagnajit/calibrated-typed-decisions/blob/main/README.md).
Remove flagged near-duplicates and repeated normalized states. Fit a
regularized logistic risk estimator on train, certify on validation and
evaluate on test. Predict agreement of the stored teacher's raw top
option with a human answer. Exclude externally calibrated probabilities,
corrected labels and human votes from features. The score-only estimator
uses probabilities, entropy and option count. Add the frozen NCM
representation of the state, instructions and options, then also its
predicted future. C and L denote the rebuilt compact and large models.
All five result columns are Brier scores, lower is better.

| Source | Fit | Risk | Test | Scores | C hist | C future | L hist | L future |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scicite | 1999 | 298 | 299 | 0.1632 | 0.1621 | 0.1601 | 0.1610 | 0.1598 |
| clinc_oos | 3000 | 260 | 266 | 0.1329 | 0.1312 | 0.1284 | 0.1306 | 0.1292 |
| go_emotions | 2998 | 293 | 300 | 0.2251 | 0.2210 | 0.2204 | 0.2220 | 0.2211 |
| amazon_massive_intent | 2989 | 265 | 264 | 0.1024 | 0.1023 | 0.1020 | 0.1021 | 0.1017 |
| amazon_polarity | 3000 | 300 | 300 | 0.0385 | 0.0385 | 0.0385 | 0.0385 | 0.0384 |
| banking77 | 3000 | 186 | 170 | 0.0925 | 0.0928 | 0.0938 | 0.0931 | 0.0928 |
| Pooled | 16986 | 1602 | 1599 | 0.1288 | 0.1276 | 0.1267 | 0.1275 | 0.1267 |

The best pooled Brier moves from 0.1288 to 0.1267. Correct across six
sources, five fixed thresholds and 13 evaluations per source including
seeds. The smallest upper bound is 8.02%. Nothing qualifies at 5%.
These 1,599 test decisions do not form independent five-field judgments
for the original workflows. No matching additional human cohort was
identified in this search. The gate therefore uses only the official split.

## Next priorities

1. Keep head + compact and rebuilt 344k as controls. Investigate the
   trace and security differences before adding another routing stage.
2. Collect new Spanish, Portuguese and French support conversations
   with verified roles, natural repetitions and independent five-field
   judgments. Validate the speaker selector out of domain.
3. Transfer adaptive feedback into a decision training objective with
   observed future outcomes and a fixed-depth control at equal coverage.
4. Keep the base error model and collect enough independent cases for
   each workflow. Check calibration drift and risk on fresh time periods.

## Reproduction

Prepare [the previous checkpoints and data](dispatch-results.md#reproduction),
including the frozen E5 cache and event windows. Install requests and
pyarrow in the research environment. Set PYTHONPATH to the repository
and OMP_NUM_THREADS to 2. Use one CUDA benchmark at a time. The fold
trainer accepts --resume for a consistent, partially completed run.

```sh
python scripts/bridge_data.py
python scripts/bridge_language.py data/typed_decisions
python scripts/bridge_speakers.py data/typed_decisions
python scripts/bridge_folds.py data/typed_decisions
python scripts/bridge_fit.py data/typed_decisions
python scripts/bridge_official.py data/typed_decisions > runs/bridge/official.txt
python scripts/bridge_official.py data/typed_decisions --replay > runs/bridge/replay.txt
python scripts/bridge_official.py data/typed_decisions --replay > runs/bridge/repeat.txt
python scripts/bridge_official.py --report
python scripts/bridge_audit.py data/typed_decisions
python scripts/bridge_fallback.py data/typed_decisions
python scripts/bridge_transfer.py data/typed_decisions --forecast
python scripts/bridge_transfer.py data/typed_decisions
pytest -q tests/test_bridge.py tests/test_dispatch.py
```
