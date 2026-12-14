"""Regression checks for the held-out group risk audit. No model or network."""

import unittest

from akasha_model.selective_risk import GateObservation, fit_and_audit


class GateEvidenceTest(unittest.TestCase):
    def test_padding_cannot_manufacture_the_59th_group(self):
        calibration = [GateObservation(f"c{i}", 0.9, True, True) for i in range(59)]
        test = [GateObservation(f"t{i}", 0.9, True, True) for i in range(58)]
        repeated = fit_and_audit(calibration, [*test, test[0]])
        self.assertEqual(repeated["test"]["accepted_groups"], 58)
        self.assertFalse(repeated["passes_test_bound"])
        for group in ("t0 ", " c0", "\tc0", "t0\u00a0", "   ", "", None, 1):
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, "group"):
                GateObservation(group, 0.9, True, True)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            fit_and_audit(calibration, [*test, calibration[0]])
        distinct = fit_and_audit(calibration, [*test, GateObservation("t58", 0.9, True, True)])
        self.assertTrue(distinct["passes_test_bound"])

    def test_truthy_labels_are_not_decisions(self):
        for value in ("false", "true", 1, 0, None):
            for flags in ((value, True), (True, value)):
                with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "boolean"):
                    GateObservation("test", 0.9, *flags)

    def test_non_numeric_or_unbounded_confidence_is_rejected(self):
        for value in (True, False, "0.9", None, float("nan"), float("inf"), -0.01, 1.01):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "confidence"):
                GateObservation("test", value, True, True)
        for value in (0, 0.5, 1):
            self.assertEqual(GateObservation("test", value, False, False).confidence, value)
