# Latent interactions, CUDA graphs and external transfer

**Keep V0 as the default.** The previous joint NCM under CUDA graph
replay remains the strongest candidate for the four official workflows.
The learned interactions help on a new intent task after adaptation.
They lose complete dossiers on the reused official test set. Independent
target traffic is still needed for #104. No tool was executed by the models.

## Starting point and design

Use the [undistilled source filter and joint decoder](coherent-results.md)
with the original third code predictor. Freeze the NCM, the provenance
projection and its three codebooks. Keep the 1,000 / 100 / 100 / 400
fit, calibration, risk and test split. Regenerate V0 with 750 updates.
The models have different pretraining costs. Use seeds 17, 29 and 41.

* **Shared context.** Compute the continuous context filter and JSON
  provenance projection once per dossier, then broadcast them over five
  questions. Keep the byte encoder question-specific because bidirectional
  attention sees different instructions. This path requires one ordered
  view per dossier. Field probability differences against the original
  filter were at most 2.99e-7 with zero winner changes.
* **Latent dependencies.** Each field receives its predicted 16, 16 and
  64-way code distributions, five padded option probabilities, shared
  context and field position. Self-attention across the five fields
  predicts residual option scores and a bounded adjustment to the
  previous pairwise weight. Zero initialization recovers the joint model.
  Train separate heads per ordered schema for 90 updates of 96 cached
  examples. Optimize tuple cross-entropy divided by five, field
  cross-entropy and .08 times mean squared correction. Choose a residual
  scale from .25, .5 and 1 on validation by exact plus field accuracy.
  Fit risk on the separate risk split. Compare with zero correction.
* **Context variation.** The augmented variant samples both original and
  archive-tagged training inputs at equal update count. The noise test
  adds a different metadata field and origin to official test inputs.
  The shift test reuses 12 previously authored situations with eight
  variants each. These probes are correlated with previous experiments.

## Dossier accuracy and risk

Brier measures the predicted probability of any field error. Lower is
better. The last columns give exact accuracy under the two perturbations.

| Model | Official exact | Field | Brier | Metadata | Authored shift |
|---|---:|---:|---:|---:|---:|
| V0 | 4.25% | 47.73% | .11843 | 4.33% | 0% |
| Joint NCM | 15.75% | 60.47% | .11817 | 15.08% | 10.42% |
| Latent | 15.17% | 61.37% | .11345 | 15.25% | 7.29% |
| Latent with augmentation | 14.42% | 60.87% | .10729 | 14.75% | 9.72% |

The augmented variant gains 10.17 points over V0 [7.08, 13.25] and
changes by −1.33 points against joint [−2.83, 0.00]. These exploratory
95% intervals resample paired dossiers 2,000 times after averaging seeds.
Its mean risk is 84.18% against 85.58% observed error. At the validation
95th percentile of risk it gets 170 of 1,147 retained dossiers correct
across seeds, compared with 184 of 1,157 for joint. On the authored
shift, its field accuracy is 31.60% versus V0's 34.38%.

## Latency on RTX 4080 SUPER

One prepacked dossier per call, 32 warmups, 400 rotating comparisons per
seed. Mean of per-seed wall-clock median / p95 in milliseconds. Capture
one graph per workflow and variant. Include tensor refresh, tuple
selection, risk and CPU readback. Exclude graph construction, JSON
packing and tokenization. Verify every replay against direct evaluation.
The maximum difference in the five decisions and risk was zero.

| Model | Eager | Graph |
|---|---:|---:|
| V0 | 1.333 / 2.344 | .431 / .680 |
| Joint NCM | 4.315 / 7.869 | .750 / 1.127 |
| Joint NCM with shared context | 4.379 / 7.723 | .759 / 1.200 |
| Augmented latent | 5.004 / 8.796 | .804 / 1.171 |

Both joint and latent pass the twice-V0 p95 criterion on this graph
benchmark. Context sharing alone showed no consistent latency advantage.
Graph replay is an experimental runner for known ordered schemas.

## Bilingual suffix screening

The simulator keeps the existing temporal rules and explicit vetoes.
On otherwise unrecognized suffixes it runs a frozen
[multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small)
encoder on up to four clauses, followed by a ridge classifier and
nearest-example margins. The model weights add about 471 MB on disk.
A vocabulary allowlist is no longer required. Explicit negative terms,
malformed clauses and overlong inputs still trigger abstention.

The initial version accepted six payment or transfer utterances as
courtesies. Add up to four negatives per eligible intent from the
[CLINC Plus](https://huggingface.co/datasets/clinc/clinc_oos) training
split and capture the semantic encoder in a fixed CUDA graph. The final
screen accepted 53 of 88 unseen courtesy examples versus two for the
lexical control. It incorrectly accepted five of 4,410 other in-scope
test utterances, including one text-message request, three affirmations
and one repeat request. These are screening errors. They are separate
from gate approvals. Some intent categories informed the pilot.

| Simulator | Correct approvals with greetings / 864 | Approvals after withdrawal / 864 | Suffix p95 |
|---|---:|---:|---:|
| V0 | 258 | 343 | .602 ms |
| Lexical filter | 294 | 0 | .948 ms |
| Semantic filter | 560 | 0 | 3.054 ms |

Reuse 288 requests and 12 greeting or 16 withdrawal phrases across
three seeds. Accuracy evaluation caches repeated suffixes. Timing
disables that cache and includes gate assessment on 288 mixed inputs
after 32 warmups. The semantic path exceeds twice V0's p95. Zero
approvals on template withdrawals cannot establish arbitrary text safety.

## External workflow and calibration

Use 15 other CLINC Plus intents and derive five linked labels per intent
in `latent_transfer.py`. The mapping is experimental. The intent corpus
does not supply these five judgments. Keep 1,500 training utterances,
300 validation and 450 test utterances with no case-insensitive overlap.
Fit new pair tables on train and calibrate success on validation.
The transfer task uses no E5 features. The official V0 checkpoint is
fine-tuned, while NCM updates a fresh latent head over frozen evidence.
Both use 300 updates, matching the same shuffled groups of up to eight
examples. Compute and prior training costs still differ.

| Transfer variant | Exact | Field | Estimated error | Brier |
|---|---:|---:|---:|---:|
| V0 adapted | 10.81% | 60.18% | 88.78% | .09062 |
| V0 adapted plus pair tables | 15.04% | 60.28% | 84.66% | .12562 |
| Frozen NCM plus new pair tables | 5.56% | 40.87% | 94.53% | .05263 |
| NCM with adapted latent head | 18.22% | 60.46% | 80.48% | .13932 |
| NCM with 96 examples per update | 31.93% | 68.70% | 66.12% | .19701 |

The larger batches provide substantially more example exposures.
The matched latent model's observed error is 81.78%. Brier values depend
on error prevalence, so a nearly always wrong model can score well by
assigning high risk. The workflow tests supervised adaptation on public
data. It gives no production authorization evidence.

## Reproduction

Run the [joint recipe](coherent-results.md#reproduction) first. Use
CUDA PyTorch, repository root on PYTHONPATH and two OpenMP threads.
The external tests use pyarrow, huggingface_hub and Transformers
(5.17.0 here). Dataset and model revisions are pinned in
`latent_semantic.py`. All generated artifacts stay under `runs/latent`.

```sh
python scripts/latent_prepare.py data/typed_decisions
python scripts/latent_fit.py data/typed_decisions
python scripts/latent_latency.py data/typed_decisions
python scripts/latent_semantic.py
python scripts/latent_transfer.py
```
