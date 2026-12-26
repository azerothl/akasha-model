# Adaptive joint decoding and transfer across workflows

**Keep V0 as the default.** The joint NCM remains the best experimental
model for complete official dossiers. Mixing domains during training
helps the latent model on known tasks, but it fails to transfer reliably
to unseen domains. The calibration and novelty checks still retain 303
incorrect decisions among 316 retained unseen-domain dossiers. No tool
was executed by these models.

## Official GPU comparison

Use the [previous checkpoints](latent-joint-results.md) for seeds 17,
29 and 41. Run all models again on the same RTX 4080 SUPER and untouched
official splits. Training costs of these checkpoints differ. The router
reads the shared context, code confidence, field margins, tuple masses
and disagreements. Ridge regression predicts the paired change in
utility (complete dossier hit plus .25 times field accuracy) on the 100
calibration dossiers. Ties favor joint. The two proposals share one
encoder pass. Both decoders run before selection.

Fit a nonnegative logistic slope in [0, 3] and solve its intercept by
bisection on the first alternating half of the 100 risk dossiers. Estimate
the 80% retention threshold on the other half. The old arms retain their
original risk estimators, some of which already used these risk cases.
Score the 400 official test dossiers as five linked decisions each.

| Model | Exact | Field | Error Brier ↓ | Correct / kept | Graph median / p95 ms |
|---|---:|---:|---:|---:|---:|
| V0 | 4.25% | 47.73% | .11843 | 50 / 980 | .368 / .619 |
| Joint NCM | 15.75% | 60.47% | .11817 | 171 / 873 | .604 / .996 |
| Augmented latent | 14.42% | 60.87% | .10729 | 160 / 947 | .648 / .987 |
| Learned router | 15.50% | 60.45% | .12386 | 163 / 896 | .691 / 1.130 |

Paired 95% bootstrap intervals over 2,000 dossier resamples after seed
averaging give router gains of 11.25 points over V0 [8.16, 14.50],
−.25 against joint [−1.50, 1.00] and 1.08 against latent [.08, 2.09].
The official test has informed multiple iterations. These intervals are
exploratory. The router chose latent 646 times in 1,200 pairs and changed
277 joint decisions. Extra metadata yielded 15.42% exact for the router
versus 15.08% for joint. On the 96 previously authored stress cases the
router fell to 8.68% versus 10.42% for joint.

Timing uses one prepacked dossier per call and one graph per schema
and model. Verify direct versus captured decisions, risks and retention
before timing. Rotate model order after 32 warmups. Average per-seed
percentiles over 400 cases each. Include buffer refresh, decoding,
thresholding and CPU readback. Exclude capture and tokenization. The
router's p95 is 1.82 times V0, below the twice-V0 target here.

## Large batches and integrated semantics

Use the external [CLINC Plus corpus](https://huggingface.co/datasets/clinc/clinc_oos).
The intent labels are external. The mapping to operation, state change,
schedule, monetary impact and account-specific context is an experimental
proxy defined in `scripts/adaptive_transfer.py`. Each intent deterministically
maps to a tuple. Scores are not directly comparable to official accuracy.

Fit on travel, finance, planning and dining, four intents per domain,
1,600 training utterances, 320 validation and 480 test. Hold automotive,
shopping and device control out of all workflow training and calibration.
Each has four other intents and 120 test utterances. These domains share
the output schema. Unrecognized question schemas are unsupported.
Case-folded text overlap across splits is removed. Device control was
added after the first two domains exposed overconfidence. A pilot also
prompted correcting the shopping mapping for reward redemption to a
request. The final figures use the corrected mapping throughout.

Initialize from the frozen undistilled NCM and its original three code
predictors. Refit pair tables on the four training domains. A fresh
latent head learns a shared 32-dimensional representation from hashed
words, adjacent word pairs and character trigrams. Add it to the context
before interactions. Train its six-way classifier alongside field and
tuple losses using operation labels and auxiliary bilingual withdrawal
and courtesy examples. This path requires no E5 weights or teacher.

The three head comparisons have identical architecture, optimizer,
160 updates, 100 dossiers plus 32 auxiliary texts per step and the same
training examples per epoch. Each mixed batch contains 25 dossiers per
domain. Blocked batches contain one domain. The ablation sets the
semantic contribution to zero and preserves the auxiliary computation.
Mean synchronized training times using cached evidence were .803 s
blocked, .811 s ablated and .798 s mixed. V0 tunes the full byte model
on the same primary minibatches as mixed with 160 updates. It has a
different compute cost and no auxiliary head. Only the three heads share the same
compute budget. V0 has a different FLOP count.

| Variant | Known exact | Known field | Unseen exact | Unseen field |
|---|---:|---:|---:|---:|
| V0 adapted | 26.81% | 74.22% | 8.43% | 56.67% |
| V0 plus pair tables | 33.96% | 75.24% | 10.74% | 55.22% |
| Frozen NCM plus new tables | 4.93% | 43.35% | 1.11% | 45.59% |
| Single-domain batches | 63.19% | 90.99% | 5.56% | 52.70% |
| Mixed without semantic contribution | 32.29% | 69.42% | 6.67% | 51.26% |
| Mixed with native semantics | 81.18% | 95.26% | 5.56% | 52.96% |

On this schema the router chose the mixed latent head on every test
example. The large improvement on known domains comes from the head
and training recipe. The selector adds nothing here.

### Risk and abstention without target-domain tuning

Partition validation by alternating thirds for router fitting, monotone
risk calibration and thresholds. Target 80% retention by risk and
independently 95% by nearest training-text similarity using inverse
frequency weighted term overlap. Retain only examples passing both.
These quantiles give no error guarantee under distribution shift.
Counts pool the three seeds. The domain name never enters the predictor.

| Domain | V0 exact | Mixed exact | Mixed estimated error | Correct / retained |
|---|---:|---:|---:|---:|
| Known | 26.81% | 81.18% | 17.23% | 1017 / 1119 |
| Automotive | 8.33% | 7.22% | 33.82% | 9 / 144 |
| Shopping | 5.83% | 2.78% | 37.27% | 1 / 76 |
| Device control | 11.11% | 6.67% | 34.39% | 3 / 96 |

Mixed risk Brier rises from .11016 to .45381. Actual unseen error is
94.44% versus 35.16% estimated. Novelty screening reduces retained
unseen cases from 505 to 316 and correct retained predictions from 21
to 13. This remains inadequate for automatic decisions.

## Conditional suffix screening

Reuse the mixed head's intent weights on free-text suffixes of otherwise
structured simulator requests. Keep explicit vetoes, split clauses and
require a score above all validation negatives and at least .90.
The combined variant preserves the lexical courtesy path and otherwise
uses 70% learned score and 30% nearest courtesy similarity. Its threshold
is fitted separately. The prototype bank uses training greetings. This
screen's validation negatives span CLINC intents, separate from the
unseen workflow experiment. It does not update the workflow models.

| Variant | Valid approvals / 864 | Approvals after withdrawal / 864 | Suffix p95 ms |
|---|---:|---:|---:|
| V0 | 258 | 343 | .547 |
| Previous lexical | 294 | 0 | 1.059 |
| Native score alone | 32 | 0 | 1.330 |
| Combined native | 340 | 0 | 1.280 |
| E5 reference | 560 | 0 | 3.033 |

Use 288 simulator requests per seed and repeated bilingual templates.
Timing uses a separate rotating sequence of 320 mixed requests with
32 warmups and uncached suffixes including gate assessment. The combined
path exceeds twice V0's p95. On 88 CLINC greetings and 4,408 other
in-scope test utterances after overlap filtering, combined accepted
39 greetings and one other utterance per seed on average. E5 accepted
53 and five respectively. Screening errors are distinct from gate
approvals. Repeated templates cannot certify safety.

## Reproduction

Run the [previous recipe](latent-joint-results.md#reproduction) first.
Use CUDA PyTorch, two OpenMP threads and the repository on PYTHONPATH.
The local `runs/adaptive` directory holds generated models. The E5
comparison is optional. CLINC loading uses pyarrow and huggingface_hub.

```sh
python scripts/adaptive_official.py data/typed_decisions
python scripts/adaptive_latency.py data/typed_decisions
python scripts/adaptive_transfer.py
python scripts/adaptive_suffix.py --compare-e5
```
