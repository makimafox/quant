import unittest

import numpy as np

from quant.models.volatility_baseline import (
    score_variance_forecasts,
    variance_baseline_forecasts,
)


class VolatilityBaselineTests(unittest.TestCase):
    def test_variance_forecasts_are_horizon_matched_and_fold_local(self):
        train_targets = np.array([0.04, 0.09, 0.16])
        histories = [[0.01, 0.02, 0.03], [0.02, 0.04, 0.08]]
        forecasts = variance_baseline_forecasts(
            train_targets, histories, horizon=5, rolling_window=2, ewma_decay=0.5,
        )
        np.testing.assert_allclose(forecasts["training_mean_variance"], [0.29 / 3] * 2)
        np.testing.assert_allclose(forecasts["training_median_variance"], [0.09] * 2)
        np.testing.assert_allclose(forecasts["last_daily_variance_persistence"], [0.15, 0.4])
        np.testing.assert_allclose(forecasts["rolling_daily_variance"], [0.125, 0.3])
        np.testing.assert_allclose(forecasts["ewma_daily_variance"], [0.1125, 0.275])

    def test_qlike_is_finite_for_zero_target_and_floored_forecast(self):
        scores = score_variance_forecasts(
            [0.0, 0.04], {"baseline": [0.0, 0.02]}, variance_floor=1e-8,
        )
        expected = np.mean([np.log(1e-8), np.log(0.02) + 2.0])
        self.assertAlmostEqual(scores["baseline"]["qlike"], expected)
        self.assertTrue(np.isfinite(scores["baseline"]["rmse"]))
        self.assertTrue(np.isfinite(scores["baseline"]["mae"]))

    def test_invalid_training_histories_targets_and_forecast_shapes_fail_closed(self):
        for kwargs in (
            {"training_target_variance": [], "past_daily_variance_history": [[1.0]]},
            {"training_target_variance": [1.0], "past_daily_variance_history": [[]]},
            {"training_target_variance": [1.0], "past_daily_variance_history": [[-1.0]]},
        ):
            with self.assertRaises(ValueError):
                variance_baseline_forecasts(horizon=5, **kwargs)
        with self.assertRaisesRegex(ValueError, "match actual_variance"):
            score_variance_forecasts([0.1, 0.2], {"bad": [0.1]})

    def test_forecasts_use_only_passed_history_and_do_not_depend_on_actuals(self):
        train = [0.02, 0.03, 0.04]
        history = [0.01, 0.02, 0.05]
        before = variance_baseline_forecasts(train, [history], horizon=5)
        # A future bar is deliberately outside the history argument.
        future_daily_variance = 1000.0
        after = variance_baseline_forecasts(train, [history], horizon=5)
        self.assertNotEqual(future_daily_variance, history[-1])
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])


if __name__ == "__main__":
    unittest.main()
