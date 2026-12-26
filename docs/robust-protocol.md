# Robust continuous follow-up

Freeze the V0 and continuous controls from the preceding CUDA experiment.
Use seeds 17/29/41, the same 128 training and 64 calibration dossiers,
160 decision updates and the existing [promotion gates](hybrid-protocol.md).
Test fresh IDs 2400–2911 in caller order, independently shuffled, sorted,
with different IDs and with unseen distractors. Compare remapped probabilities,
winners, complete valid tuples, Brier and ready errors by seed. An unchanged
answer is useful only if meaningful changes still affect decisions. Check
the permission counterfactual. Keep synthetic and production qualification
separate. Run alternating warmed single-request CUDA graphs including packing
and gate. Report all seeds, never select on test.

Keep the official typed-decisions split and the previous 3-epoch protocol.
Require a positive paired lower bound on official exact gain and no workflow
regression above two percentage points before considering a general switch.
The official test was used in earlier experiments. #104 still governs production.
Sudoku, optional text generation and existing controller tests are separate
experiments and cannot qualify an authorization model.
