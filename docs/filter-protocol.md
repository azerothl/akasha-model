# Filter and abstention protocol

Keep V0 and wide robust checkpoints, seeds 17/29/41. Fit the new model only on
the same training dossiers and wide augmentations. Estimate feature frequency
on original training contexts. Calibrate temperature on the usual calibration
split. Set a selective threshold per model on calibration confidence to retain
at least 95% of complete predictions. Report coverage, exact among retained,
correct decisions lost and false-ready counts both before and after selection.
Use IDs 6200–6711 for caller order, shuffled Choice, canonical, changed IDs,
unseen metadata, and a separate stress with action words in metadata. Include
a permission counterfactual. Keep prior promotion criteria including coverage,
absolute false-ready counts, p95 and official transfer. Production still requires
#104. Report Sudoku independently with frozen search, ascending, V0, robust
and tied iterative digit scoring at 1 and 4 rounds on the same boards.
