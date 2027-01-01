# RED evidence selector (experimental, Path B)

Related: [Brain #40](https://github.com/azerothl/akasha-brain/issues/40),
[Model #147](https://github.com/azerothl/akasha-model/issues/147), #104 and #127.
Reference: Lin & Zhang, [Retrieve, Expand, Decide](https://arxiv.org/abs/2612.51072v1),
31 December 2026.

The host hands this selector at most six **already admitted** immutable
evidence excerpts. One typed Choice evaluates all singleton and two-source
bundles plus an explicit insufficient-context option in one decision. Menu
names are aliases; the host maps them back to the original source identifiers.
No model-produced identifiers are trusted. The result is a proposal, never a
permission or tool call. Recheck admission immediately before delivering any
original observation. Do not retain excerpts in the model or use a prediction
as an authorization. Path A and existing gate thresholds are unchanged.

`MaskEvidenceSelector` loads a **local Tiny MASK checkpoint** via the existing
safe loader. It uses actual packed attention-mask token counts, counts zero
generated tokens, and rejects truncated state/options instead of silently
dropping evidence. Older checkpoints with inadequate context or different
domains may not be suitable. No model is downloaded or trained here.

```sh
python -m unittest discover -s tests -p test_red_selector.py -v
pytest -q tests/test_gate_path_a.py tests/test_red_selector.py
```

The test using a randomly initialized Tiny checkpoint is an inference/packing
smoke test, not a quality evaluation; it requires the torch extra. All other
tests use a deliberately injected predictor for contract validation only.

To evaluate quality, use Brain's `bench.run_red_benchmark --checkpoint PATH`
with a local checkpoint whose training provenance excludes the benchmark test
and calibration worlds. Brain fits the abstention threshold on the independent
calibration partition, not the test. The decision probability is a **bundle**
probability, not evidence truth or permission. Brier and ECE score exact bundle
selection; they are not a formal upper risk bound or an authorization metric.
No quality, cost, or latency claim is made without running the real checkpoint.
