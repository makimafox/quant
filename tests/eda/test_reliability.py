"""Focused tests for exploratory statistical reliability controls."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quant.eda.pipeline import _cost_sensitivity, _evaluate, _hac_mean_test, _holm_adjust, _volatility_regime_metrics


class ReliabilityGuardrailTests(unittest.TestCase):
    def test_hac_uncertainty_changes_when_serial_order_is_preserved(self):
        rng = np.random.default_rng(606)
        serial = np.empty(2000)
        serial[0] = 0.0
        for index in range(1, len(serial)):
            serial[index] = .9 * serial[index - 1] + rng.normal()
        serial += .08
        shuffled = rng.permutation(serial)

        serial_stat, serial_p = _hac_mean_test(serial, lags=20)
        shuffled_stat, shuffled_p = _hac_mean_test(shuffled, lags=20)

        self.assertIsNotNone(serial_stat)
        self.assertIsNotNone(shuffled_stat)
        self.assertLess(abs(serial_stat), abs(shuffled_stat))
        self.assertGreater(serial_p, shuffled_p)

    def test_screen_skips_below_complete_sample_floor(self):
        rows = 29
        frame = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=rows, tz="UTC"),
            "fixture_feature": np.arange(rows, dtype=float),
            "future_log_return_1": np.linspace(-.01, .01, rows),
            "label_start": pd.date_range("2024-01-02", periods=rows, tz="UTC"),
            "label_end": pd.date_range("2024-01-02", periods=rows, tz="UTC"),
        })
        result = _evaluate(frame, 1, ["fixture_feature"])
        self.assertEqual(result["status"], "skipped")
        self.assertIn("fewer than 30", result["reason"])

    def test_candidate_holm_family_retains_unavailable_hypotheses(self):
        hypotheses = [
            {"feature": "a", "validation_loss_p_value": .01},
            {"feature": "b", "validation_loss_p_value": None},
            {"feature": "c", "validation_loss_p_value": .02},
        ]
        _holm_adjust(hypotheses)
        self.assertEqual(len(hypotheses), 3)
        self.assertEqual([item["validation_loss_p_value_holm"] for item in hypotheses], [.03, 1.0, .04])
        self.assertEqual(hypotheses[1]["holm_adjustment_input_status"], "conservative_p_equals_1_unavailable")

    def test_regime_threshold_uses_training_rows_only(self):
        train = pd.DataFrame({"volatility_20": np.arange(1.0, 101.0)})
        validation = pd.DataFrame({"volatility_20": [20.0, 40.0, 80.0, 100.0]})
        actual = np.array([.01, -.01, .02, -.02])
        prediction = np.array([.005, -.005, .01, -.01])
        baseline = np.zeros(4)

        baseline_metrics = _volatility_regime_metrics(train, validation, actual, prediction, baseline)
        perturbed = validation.copy()
        perturbed.loc[2:, "volatility_20"] = 1e9
        changed_metrics = _volatility_regime_metrics(train, perturbed, actual, prediction, baseline)

        self.assertEqual(baseline_metrics["threshold_value_from_training_only"],
                         changed_metrics["threshold_value_from_training_only"])
        self.assertEqual(baseline_metrics["threshold_value_from_training_only"], train["volatility_20"].quantile(.75))

    def test_cost_stress_is_explicitly_illustrative_and_monotone(self):
        result = _cost_sensitivity(
            actual=np.array([.01, -.005, .003, -.002]),
            prediction=np.array([.01, .01, -.01, -.01]),
            cost_bps=(0, 1, 5, 10, 20),
        )
        self.assertEqual(result["status"], "illustrative_only")
        self.assertIn("no executable fill model", result["return_proxy"])
        net = [scenario["net_return_bps_per_observation"] for scenario in result["scenarios"]]
        self.assertTrue(all(left >= right for left, right in zip(net, net[1:])))


if __name__ == "__main__":
    unittest.main()
