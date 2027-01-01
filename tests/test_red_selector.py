import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from akasha_model.red_selector import Candidate, menu, select


class RedSelectorTests(unittest.TestCase):
    def setUp(self):
        self.rows = (Candidate("one", "first source"), Candidate("two", "second source"),
                     Candidate("private", "not permitted"))

    def test_joint_selection_and_pre_filter(self):
        def predict(request):
            self.assertNotIn("not permitted", request.state)
            options = request.questions[0].options
            return {"proofs": {"value": "A+B", "probabilities": {
                o.name: float(o.name == "A+B") for o in options}}}, 24
        selected = select("question", self.rows, predict=predict, allowed=lambda i: i != "private")
        self.assertEqual(selected.ids, ("one", "two"))
        self.assertEqual(selected.input_tokens, 24)

    def test_revocation_after_inference(self):
        permits = {"one", "two"}
        def predict(request):
            permits.clear()
            return {"proofs": {"value": "A", "probabilities": {
                o.name: float(o.name == "A") for o in request.questions[0].options}}}, 20
        result = select("q", self.rows, predict=predict, allowed=permits.__contains__)
        self.assertEqual(result.ids, ())
        self.assertEqual(result.reason, "admission_changed")

    def test_rejects_unknown_probability_and_id(self):
        result = select("q", self.rows, predict=lambda _: (
            {"proofs": {"value": "invented", "probabilities": {"invented": 1.0}}}, 1),
            allowed=lambda _: True)
        self.assertEqual(result.reason, "invalid_distribution")
        self.assertEqual(result.ids, ())

    def test_none_and_duplicates(self):
        result = select("q", self.rows, predict=lambda r: (
            {"proofs": {"probabilities": {o.name: float(o.name == "none")
                                           for o in r.questions[0].options}}}, 18),
            allowed=lambda _: True)
        self.assertEqual(result.reason, "model_abstained")
        with self.assertRaises(ValueError):
            menu("q", (self.rows[0], self.rows[0]))

    def test_no_admissible_does_not_invoke_model(self):
        result = select("q", self.rows, predict=lambda _: self.fail("model invoked"),
                        allowed=lambda _: False)
        self.assertEqual(result.reason, "no_admissible_evidence")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch extra not installed")
    def test_real_tiny_checkpoint_smoke(self):
        # Random weights test the real packing/runtime, not model quality.
        import torch

        from akasha_model.decision import make_decision_model, save_decision_checkpoint
        from akasha_model.red_selector import MaskEvidenceSelector

        config = {"encoder": "tiny", "width": 16, "encoder_layers": 1,
                  "encoder_heads": 2, "head_layers": 1, "max_len": 512,
                  "head_max_len": 256, "option_max_len": 32}
        with TemporaryDirectory() as path:
            checkpoint = Path(path) / "smoke.pt"
            model, _ = make_decision_model(config, torch.device("cpu"))
            save_decision_checkpoint(checkpoint, model, config)
            scorer = MaskEvidenceSelector(checkpoint)
            result = select("which sources?", self.rows[:2], predict=scorer.predict,
                            allowed=lambda _: True)
            self.assertGreater(result.input_tokens, 0)
            self.assertTrue(set(result.ids) <= {"one", "two"})
            self.assertIsNotNone(result.probability)

    def test_menu_maximum(self):
        _, options = menu("q", tuple(Candidate(str(i), str(i)) for i in range(6)))
        self.assertEqual(len(options), 22)
        self.assertTrue(all(len(ids) <= 2 for ids in options.values()))


if __name__ == "__main__":
    unittest.main()
