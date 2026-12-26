# Latent transitions and automatic selection of demonstrations

Keep V0 as the default. The joint CUDA Graphs checkpoint still leads on
official exact accuracy. A single factorized model meets the latency budget
but struggles with unfamiliar combinations and accepts too many wrong answers.

## Official typed decisions

Rerun on a GeForce RTX 4080 SUPER with CUDA Graphs and seeds 17, 29 and 41.
We preserve the 1,000 training, 100 validation, 100 risk and 400 test cases.
The second comparison interleaves the following three models on the same
400 queries. Metrics are means across independently deployed seeds.

| Model | Exact % | Field % | Error Brier ↓ | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current V0 | 4.25 | 47.73 | 0.1184 | 0.352 | 0.578 |
| Joint NCM | 15.75 | 60.47 | 0.1182 | 0.582 | 0.807 |
| Joint plus transitions | 15.42 | 60.32 | 0.1846 | 0.611 | 0.844 |

The transition head scored 55, 63 and 67 exact against 66, 63 and 60 for
joint. The four-hit aggregate gap does not establish a reliable difference.
The new head reports raw error probability here. Existing graphs include
the prior retention check. The new graph returns risk without a retention
threshold. No actions are executed.

## What changed

1. **Latent transitions.** A gated cumulative update over five ordered field
   embeddings produces a 48-dimensional state at each prefix. Each state
   forecasts all remaining fields. The final decision adds five residuals
   to joint tuple scores. Train on tuple cross-entropy, future field loss
   weighted by 0.4 and error prediction weighted by 0.2. The official path
   uses frozen context, multiscale NCM codes and field probabilities per
   schema. The CLINC path uses the frozen factorized model. Both see the full
   request. These are forecasts inside one decision. The data lack observed
   future actions or environmental consequences.
2. **Combinations.** For CLINC replace 32 of 100 training examples per step
   with recombinations of operation, constraint and effect embeddings, moving
   corresponding labels together. Remove the original tuple prior on these
   synthetic examples. Some combinations may be implausible. Compare with
   100 real examples per step. Both use 160 AdamW updates at 0.002.
3. **Single model.** Share one NCM backbone and one transition encoder across
   decision, suffix and risk outputs. CLINC retains the native text embedding
   alongside the backbone. There is no three-model voting. The three seeds
   measure variation. Older [ensemble figures](episode-results.md) use a
   different deployment and are not directly comparable.
4. **Automatic selection.** Shuffle 16 examples per workflow across all eight
   workflows. Select 16 of 128 using the previous learned similarity weights
   on lexical, native and factor features. Remove the workflow index from
   graph inputs. V0 gets the identical bank with lexical ranking. The bank
   contains labelled target examples, even though domain identity is hidden
   at query time. There is no test-time gradient update.

## CLINC transfer

Use the [previous splits and label mappings](episode-results.md) with 480
familiar and 480 held-out queries. The five fields are intent-derived proxies.
Bank results average ten draws and three seeds over **the same queries**.
Rows without a bank use each query once per seed.

| Predictor | Known exact % | Unseen exact % | Unseen field % | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| V0 | 26.60 | 8.06 | 57.44 | 0.726 |
| Joint plus factors | 92.92 | 8.75 | 57.14 | 1.029 |
| Transitions without recombination | 93.54 | 9.24 | 57.40 | — |
| Transitions with recombination | 92.92 | 9.17 | 57.40 | 1.052 |
| Same with risk calibration | 92.92 | 9.17 | 57.40 | 1.156 |
| Automatic NCM retrieval | 88.15 | 81.04 | 90.71 | 1.125 |
| V0 plus lexical retrieval | 77.59 | 81.49 | 90.86 | 0.692 |

Automatic NCM retrieval wins 30/30 paired seed-draw comparisons on familiar
queries but only 8/30 on unfamiliar queries. Rotating demonstration labels
drops exact to 8.01% and 10.15% respectively. The learned memory still relies
on labelled examples. Retrieval can hurt familiar inputs.

### What the prefix learns

From the first field state, the recombined head predicts 4,930/5,760 remaining
fields correctly on known queries (85.59%) and 3,574/5,760 (62.05%) on unseen
queries. A constant per-field training majority gets 62.50% and 59.38%.
The prefix is causal over the supplied embeddings, which already encode the
request and can share underlying concept features.

Of 480 unseen queries, 90 have tuples absent from the source training set.
Without demonstrations the three seeds yield 18/270 exact for V0, 0/270 for
the factorized baseline, 0/270 for plain transitions and 2/270 with recombination.
These are repeated evaluations of 90 cases.

### Abstention

The raw risk head is overconfident. Fit four extra transition models per
seed with one entire workflow excluded each time using the corresponding
previously masked backbone features and heads. Fit a logistic correction on
alternating validation rows from full and masked runs using raw risk, top
probabilities, lexical distance and change from the prior. Set an 80th
percentile cutoff capped at 0.5 on the other familiar validation rows.

| Without demonstrations | Raw Brier | Corrected Brier | Accepted | Correct among accepted |
| --- | ---: | ---: | ---: | ---: |
| Known | 0.0707 | 0.0757 | 1,195/1,440 | 1,174/1,195 |
| Unseen | 0.9024 | 0.1854 | 216/1,440 | 35/216 |

The correction is insufficient on unseen domains. The retrieval arm uses
vote confidence separately and does not inherit these acceptance results.

## Reproduction

Run the [episode recipe](episode-results.md#reproduction) first. Use CUDA
PyTorch, two OpenMP threads and the repository on PYTHONPATH. Replace
data/typed_decisions with the location of the unchanged official files.
Generated weights stay under runs/transition.

```sh
python scripts/adaptive_official.py data/typed_decisions
python scripts/adaptive_latency.py data/typed_decisions
python scripts/transition_fit.py data/typed_decisions
python scripts/transition_official.py data/typed_decisions
python scripts/transition_risk.py
python scripts/transition_transfer.py
python scripts/transition_novel.py
```

Times are per-seed wall-clock percentiles averaged over seeds. Rotate graph
order after 32 warmups on prepacked single requests with CPU readback.
Exclude graph capture, tokenization and bank encoding. CLINC times use the
first draw on 480 unseen requests. Check eager versus graph every tenth
official and fifteenth CLINC request, plus all timed CLINC choices against
batched predictions. Small timing differences can reflect scheduling noise.
The transfer script emits exact counts, correct field counts and Brier,
then accepted and correct accepted counts for the calibrated arm. The novel
tuple diagnostic reports novel exact, novel fields, suffix fields and suffix
exact in that order.
