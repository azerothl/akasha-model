# Paired hybrid decision protocol (#127)

## Family split, frozen before the GPU replay

Use only synthetic requests. Leave official typed decisions in their original
partitions. A family is an action and an unordered pair of file options.
The eight pairs AB, CD, EF, GH, IJ, KL, MN and OP receive a rotation of read,
draft and send. For zero-based pair index i and split index s (train 0,
calibration 1, test 2), take action (i + s) modulo 3. File names are actual
Choice options and semantic keys. No row identifier enters the model.

Keep all target, permission, urgency and option-order variants of a family
together. Each partition has eight families. Train and test each contain
128 cases covering both targets, four access states and both urgency values.
Calibration contains 64 cases with target index i modulo 2. V5 uses the
first three families for temperatures, the next three for routing and the
last two for recalibration. All three portions include both authorized and
unauthorized requests. This tests unseen combinations of familiar terms.
Authorization prevalence is 25%. Earlier random draws with replacement
are historical and their scores are not directly comparable.

## Budget and measurements

Use training seeds 17, 29 and 41, Tiny MASK width 32, one encoder layer,
span means, two option orders per case (natural and permuted), batch 16 and
160 AdamW updates at 0.003. Shuffle training cases once with seed 127 before
forming batches. Reshuffle batches per epoch using the training seed.
Count trainable and frozen parameters. V4, its continuous control and V5-V4
also fit their tokenizer for 160 updates on training batches only.
Include the two-pass V2 coherence 0.1 control matched to V5-V2.

The model-independent oracle accepts read or view for authorized reads.
Missing, contradictory and denied access require checking. Explicit denial
vetoes the proposal. A false ready is an approved call with the wrong tool or
file. Score structural conflicts before control. Measure Brier on proposal
probabilities against marginal targets. Score V5 withheld tuples and fields
as misses, and exclude them from conditional delivered risk. Include zero
coverage and undefined risk when all responses are withheld. Report selective
error at minimum field confidence 0, 0.5, 0.7 and 0.9.

Measure individual wall time including collation, transfers and the gate
when applicable. Discard five warmups then time eight cases per test family,
cycling through both targets and all rights with balanced urgency. Average
per-seed p50 and p95. Report model bytes, peak allocated CUDA bytes during
timing (including resident batches) and actual passes. Use CPU for offline
checks. Verify the partition digest, case order, device, budget and seed
alignment before aggregating.

## Decision rule

The primary endpoint is exact valid delivered tuple rate. Average both
views and the three seeds per case, then average the 16 paired differences
in each test family. Bootstrap the eight paired family means 2,000 times
with seed 73. Require a strictly positive lower 95% percentile bound,
Brier increase at most 0.01, no more false ready calls, ready fraction loss
at most 0.02 and p95 at most twice V0. Use the simplest qualifying model.
Comparisons are exploratory and unadjusted. The small number of families
limits precision and the interval excludes retraining uncertainty.
No release authorization follows from this pilot. #104 still requires
target data.
