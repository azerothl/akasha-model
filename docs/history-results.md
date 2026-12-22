# Conditional NCM, native encoding and event histories

Keep V0 as the default. The best research baseline for a single dossier
is the conditional NCM with three E5 segments. Use the associative model
for experiments with timestamped observations. The official data do
not establish a benefit from the extra memory.

## Five-field GPU benchmark

Use the [previous conditional checkpoint and event memory](orders-results.md).
Keep the original split of 1,000 training, 100 validation, 100 risk and
400 test dossiers. Each workflow has 100 test dossiers. All six models
ran on an RTX 4080 SUPER with seeds 17, 29 and 41. The same 400 cases
are reused across seeds. Exact requires all five decisions to be correct.

| Model | Exact % | Field % | Median ms | p95 ms | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| V0 | 4.25 | 47.73 | 0.734 | 1.093 | 0.0406 |
| Joint NCM | 15.75 | 60.47 | 1.378 | 1.965 | 0.1235 |
| Conditional NCM | 16.75 | 59.65 | 1.410 | 1.965 | 0.1294 |
| Conditional + E5 | **19.67** | **64.72** | 1.436 | 2.485 | 0.1507 |
| Conditional + E5 + memory | 19.25 | 64.62 | 1.502 | 2.501 | 0.1490 |
| Conditional + native + memory | 17.75 | 62.12 | 1.524 | 2.521 | 0.1369 |

Rotate the order of six CUDA graphs for each request after 32 warmups.
Compare the five outputs and confidence with eager execution for every
case. Include static input copies and host readback. Exclude capture,
packing and E5 embedding. Native inference includes the student with
prepacked trigram IDs. Average per-seed percentiles. The GPU was shared
under variable load. V0 p95 ranged from 0.649 to 1.713 ms. The three
new variants exceed twice the mean V0 p95 in this run. Absolute timing
needs a dedicated device for qualification.

Brier measures the squared error of the winning joint probability against
exact success. It also depends on the base success rate. With thresholds
0, 0.1, 0.25 and 0.5, no seed of any model including V0 qualifies for a
one-sided 5% error bound at 95% confidence with Bonferroni correction.
Certified coverage is zero. Retaining V0 does not certify it for automation.

### Contribution of each component

Freeze the conditional scores over all five-field combinations. For each
workflow split the context into three segments. Use the task, agent with
constraints and trace summary for agents. Use the first message, account
context and final message for customer service. Use order, delivery with
vendor history and invoice with payment for invoices. Use history, principal
with context and alert for incidents. These are views of one dossier.
They do not supply observed consequences of actions.

* The E5 control uses the mean vector and the last minus the first vector.
* The memory arm also retrieves status probabilities and match scores from
  the frozen event bank. It updates the first observation with the last,
  using the middle vector as a relation cue. That cue may be unrelated to
  time, especially outside conversations.
* The native arm substitutes a 611,008-parameter encoder trained on byte
  trigrams. It imitates frozen E5 vectors by cosine and contrastive loss
  for 600 updates per seed. Each batch samples 64 of 3,000 training segments
  and 128 short phrases or spans. These include 4,096 NCM training spans,
  template sentences, conflicts and training bank entries. E5 is used
  during fitting. Native inference retains the frozen bank and requires
  no running E5 encoder.

Train each residual head for 100 updates per workflow with batches of 48.
Choose the residual scale on validation log loss. Test labels enter only
evaluation. E5 processes up to 160 tokens per segment. The student keeps
up to 384 trigrams using both ends of a long segment.

| Model | Exact counts across seeds | Added metadata % | Authored stress % |
| --- | --- | ---: | ---: |
| Conditional | 69 / 70 / 62 | 16.58 | 13.19 |
| With E5 | 79 / 79 / 78 | 19.25 | 19.10 |
| With E5 and memory | 71 / 85 / 75 | 18.83 | 9.72 |
| With native and memory | 72 / 65 / 76 | 16.83 | 10.07 |

Extra archival metadata perturbs the 400 test cases. The 96 stress
examples repeat 12 authored scenarios with hypothetical labels. On the
official test, E5 alone improves customer service from 6.33% to 14.33%
but reduces agent trace accuracy from 30% to 27.33%.

| Difference on clean dossiers | Gains / losses across repeats | Points | Paired 95% interval |
| --- | ---: | ---: | ---: |
| E5 vs conditional | 92 / 57 | +2.92 | +0.42 to +5.33 |
| E5 with memory vs conditional | 88 / 58 | +2.50 | +0.08 to +4.83 |
| Native with memory vs conditional | 69 / 57 | +1.00 | −1.08 to +3.00 |
| E5 with memory vs E5 | 37 / 42 | −0.42 | −1.75 to +0.92 |

Average seeds per dossier before bootstrapping 10,000 paired samples
within workflows. Intervals are exploratory given repeated test reuse and
multiple model comparisons.

## Semantic encoding cost

On seed 17 rotate four paths over all 400 dossiers after 16 warmups.
Keep the base NCM inputs prepared. For each fusion include extracting
the three strings, tokenizing, transferring and encoding them, graph
replay and readback. Both uncached E5 variants reproduce every cached
decision. The isolated encoder row uses prepared IDs and returns vectors.

| Uncached semantic paths | Median ms | p95 ms |
| --- | ---: | ---: |
| Conditional + E5 | 15.669 | 21.190 |
| Conditional + E5 + memory | 15.971 | 21.719 |
| Conditional + native + memory | 3.710 | 5.637 |
| Native encoder alone, prepared IDs | 0.660 | 1.343 |

Across two earlier runs without the E5 control, E5 with memory took
11.642 and 22.207 ms p95. Native with memory took 2.079 and 5.745 ms.
The encoder alone varied from 0.427 to 1.430 ms p95. Sub-millisecond
latency is unreliable even for the isolated student under contention.

On the previous nine plan views the student finds 7,163 optimal plans out
of 10,368 presentations (69.09%). The previous E5 score was 91.24%.
Reusing the E5 risk rule with the student accepts 210 of 4,992 contradictory
presentations, all with “concurrently”. An exploratory rule that requires
host resolution of every parsed multi-event clause rejects all 4,992. It
also drops 224 correct accepts on separate temporal probes. It preserves
1,580 accepted decisions across the nine original views. The parser knows
the separator vocabulary. This rule provides no guarantee for arbitrary text.

## Timestamped histories

The host supplies field names, timestamps, expiry and authenticated source
identities. The local event log can be serialized as JSON and restored
with the host's current authority list. The caller owns persistence and
integrity. Ignore future and unauthorized reports. The latest authoritative
timestamp wins. Withdrawal, expiry or disagreement at that timestamp makes
the field unknown until a fresh report arrives. No old permission revives.

Generate 320 shuffled histories per length. Restore a snapshot halfway
through each stream and check resolution against the generated target.
The eight strata cover withdrawal, expiry, disagreement, future reports,
untrusted sources, stale reports, correction and ordinary updates. Reject
120 incomplete snapshots per length before accepting decisions. Report
accuracy on the remaining 200 per length, averaged over three seeds,
before learned abstention. The simulator supplies its existing host veto
for plans. The adapted V0 predicts only the first action. First-action
accuracy credits any action with an optimal continuation.

| Events | V0 first % | E5 first % | Native first % | Last arrival E5 plan % | Resolved E5 plan % | Resolved native plan % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 38.33 | 89.83 | 76.67 | 57.33 | 85.67 | 74.33 |
| 16 | 39.00 | 88.33 | 69.33 | 38.33 | 86.83 | 67.17 |
| 32 | 38.33 | 82.33 | 72.17 | 41.67 | 80.17 | 69.33 |

The comparison with last arrival isolates the value of host resolution
including provenance and timing. It does not isolate a learned memory gain.
The simulator uses only eight underlying states. No external actions run.

For 32 events, CPU resolution alone took 0.015 ms p95. Prepacked GPU p95
was 1.675 ms for V0 first action, 4.328 ms for the cached E5 plan and
4.437 ms for the native plan. These timings include budget dispatch before
selective abstention. On seed 41, one E5 plan changed from index 13 in a
batch to 12 in single-request replay. Single-request eager agreed with the
graph. Both start with terminal referral, so the second action is unused
and utility is identical.

## Selective risk under workflow shift

Fit logistic risk on 480 simulated histories and choose thresholds on
480 separate histories from different workflows. Each split has 300
complete histories. Fit on complete snapshots only. Use regret and memory
diagnostics and a corrected grid of 0.80, 0.90, 0.95 and 0.99. Test on
960 new histories from four workflows with mixed English, French and
Spanish wording. Count incomplete snapshots as abstentions in coverage.

* E5 selects 0.80 for all seeds and accepts 1,489 of 2,880 presentations
  with 103 errors (6.92%). The native model qualifies on only one seed
  and accepts 18 presentations with one error.
* A diagnostic E5 threshold of 0.95 accepts 1,200 with 17 errors. Freeze
  this threshold before generating 960 more histories in four additional
  workflows with a mix of familiar and new phrases. Keep all weights fixed.

| E5 confirmation | Accepted / 960 | Errors | One-sided 95% upper bound |
| --- | ---: | ---: | ---: |
| Seed 17 at 0.95 | 440 | 12 | 4.38% |
| Seed 29 at 0.95 | 436 | 0 | 0.68% |
| Seed 41 at 0.95 | 471 | 19 | 5.86% |

At 0.95 E5 accepts 46.77% of confirmation presentations with 31 errors in
1,347 accepts (2.30%). The original threshold gives 87 errors in 1,555.
Native at fixed 0.95 gives 84 errors in 464. The same histories repeat
across seeds. Per-seed binomial bounds are nominal diagnostics on this
stratified simulator, with no simultaneous guarantee across seeds or
workflow shifts. The strict E5 policy still misses the 5% target on one
seed. No simulated threshold is applied to official dossiers.

## Reproduction

Prepare the [previous checkpoints and caches](orders-results.md#reproduction),
including the local multilingual E5 snapshot and NCM training shard.
Set the repository on PYTHONPATH and use two OpenMP threads. Run the
following sequentially on CUDA. Keep generated artifacts under runs/history.

```sh
python scripts/history_fit.py data/typed_decisions
python scripts/history_official.py data/typed_decisions
python scripts/history_audit.py data/typed_decisions
python scripts/history_latency.py data/typed_decisions
python scripts/history_risk.py
python scripts/history_confirmation.py
```
