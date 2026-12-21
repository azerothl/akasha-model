# Paired hybrid decision protocol (#127)

Freeze before evaluation. No official records enter this synthetic pilot.
Each independent dossier has two views (natural and permuted) in one split.
Train on dossiers 0–127, calibrate on 128–191, test on 192–319.
Use seeds 17, 29 and 41, Tiny MASK width 32, one encoder layer, span means,
two option permutations per update, batch 16 dossiers, 160 AdamW updates
at 0.003. Count trainable and frozen parameters, and any extra tokenizer fit.
Use the same inputs and training budget. Compare wall time separately, including
collation and the gate for single requests after warmup. Report model bytes,
device peak allocated bytes on CUDA and actual passes. Use CPU for offline tests.

Primary endpoint is exact valid tuple rate, averaged across both views and
training seeds. Bootstrap paired dossier differences 2000 times with seed 73.
Require lower 95% bound above zero, Brier increase at most 0.01, no more
false ready calls, coverage loss at most 0.02 and p95 at most twice V0.
Use the simplest qualifying model. The exploratory comparisons are unadjusted.
No release authorization follows from this pilot. #104 still requires target data.

Calibration only selects temperatures and routing thresholds. Report selective
error at fixed confidence cutoffs, including undefined risk at zero coverage.
The oracle permits equivalent tools and checks full combinations independently
of planner thresholds. A ready call is false if its action or argument violates
the dossier. A contradiction is a structural conflict even before the gate.
