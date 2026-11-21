import unittest
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from quant.models.backtest import BacktestConfig, simulate_strategy, trade_log_return_attribution
from quant.features.gold import GOLD_CORE_FEATURES, GOLD_FEATURE_COLUMNS
from quant.models.metrics import (
    block_bootstrap_mean_ci, block_bootstrap_mean_test, forecasting_metrics,
    holm_adjust, trading_metrics,
)
from quant.models.research_pipeline import (
    _feature_groups, _inner_split, _ridge_fit_predict, _source_digest, _tune_threshold,
    predict_ridge_from_artifact,
)
from quant.models.signals import forecast_to_signal, tune_return_threshold


class GoldResearchComponentsTest(unittest.TestCase):
    def test_signal_direction_threshold_and_modes(self):
        forecast = np.log1p([0.03, -0.04, 0.01])
        np.testing.assert_array_equal(
            forecast_to_signal(forecast, threshold=0.02), [1.0, -1.0, 0.0]
        )
        np.testing.assert_array_equal(
            forecast_to_signal(forecast, mode="long_only"), [1.0, 0.0, 1.0]
        )
        self.assertEqual(tune_return_threshold(forecast[:2], forecast[:2], candidates=(0, .02)), 0.0)

    def test_backtest_uses_both_costs_and_prevents_overlapping_trades(self):
        close = np.array([100.0, 110.0, 121.0, 133.1, 146.41, 161.051])
        dates = pd.date_range("2024-01-01", periods=len(close))
        signals = np.ones(len(close))
        curve, trades = simulate_strategy(
            signals, close, dates, BacktestConfig(horizon=2, cost_bps_per_side=10),
        )
        self.assertEqual(len(trades), 2)
        self.assertEqual(trades.holding_observations.tolist(), [2, 2])
        self.assertEqual(trades.entry_date.tolist(), [str(dates[0]), str(dates[2])])
        self.assertAlmostEqual(trades.iloc[0].net_return_on_entry_equity, (0.999 * 1.21 * 0.999) - 1, places=9)
        self.assertTrue((curve.position.abs() <= 1).all())
        self.assertTrue((curve.cash_balance >= 0).all())
        self.assertTrue((curve.position_notional.abs() <= curve.equity + 1e-12).all())

    def test_trade_attribution_adds_in_log_space_and_reconciles_equity(self):
        close = np.array([100.0, 110.0, 100.0, 100.0])
        dates = pd.date_range("2024-01-01", periods=len(close))
        curve, trades = simulate_strategy(
            np.array([1.0, -1.0, 0.0, 0.0]), close, dates,
            BacktestConfig(horizon=1, cost_bps_per_side=10),
        )
        attribution = trade_log_return_attribution(trades, close, pd.Series(dates))
        self.assertEqual(attribution["long_trades"], 1)
        self.assertEqual(attribution["short_trades"], 1)
        self.assertAlmostEqual(
            attribution["reconstructed_total_log_return"],
            np.log(curve.equity.iloc[-1]), places=12,
        )
        self.assertNotAlmostEqual(
            trades.net_return_on_entry_equity.sum(), curve.equity.iloc[-1] - 1.0,
            places=5,
        )

    def test_metrics_return_forecast_and_dependence_aware_interval(self):
        metric = forecasting_metrics(np.array([.1, -.1]), np.array([.08, -.12]))
        self.assertAlmostEqual(metric["return_mae"], .02)
        self.assertEqual(metric["directional_accuracy"], 1.0)
        ci = block_bootstrap_mean_ci(np.tile([.01, -.01], 30), replicates=100)
        self.assertEqual(ci["method"], "circular_moving_block_bootstrap")
        self.assertLessEqual(ci["ci_95_low"], ci["mean"])
        test = block_bootstrap_mean_test(np.tile([.01, -.01], 30), replicates=100)
        self.assertIn("p_value_unadjusted", test)
        self.assertEqual(holm_adjust([.01, .04]), [.02, .04])

    def test_annualized_metrics_require_explicit_frequency(self):
        curve = pd.DataFrame({"equity": [1.0, 1.1, 1.05], "position": [0, 1, 0]})
        metrics = trading_metrics(curve, pd.DataFrame())
        self.assertIsNone(metrics["sharpe_ratio"])
        self.assertIsNone(metrics["annualized_return"])
        self.assertEqual(trading_metrics(curve, pd.DataFrame(), annualization_periods=252)["annualization_assumption"],
                         "252 observed Gold rows per year (assumption)")

    def test_source_ablation_groups_use_asset_provenance(self):
        names = [*GOLD_FEATURE_COLUMNS]
        names.extend(f"silver_native_{index}" for index in range(38))
        names.extend(f"market_native_{index}" for index in range(4))
        groups = _feature_groups(pd.DataFrame(columns=names))
        self.assertEqual(len(groups["gold_only"]), len(GOLD_CORE_FEATURES))
        self.assertEqual(len(groups["all_features"]), 117)
        self.assertTrue(set(groups["gold_only"]).issubset(groups["gold_silver"]))
        self.assertTrue(set(groups["gold_only"]).issubset(groups["gold_market"]))
        self.assertFalse(any(name.startswith("silver_") for name in groups["gold_only"]))
        self.assertEqual(len(groups["gold_silver"]), len(GOLD_CORE_FEATURES) + 7 + 38)

    def test_inner_split_purges_label_horizon_and_source_hash_is_read(self):
        fit, tuning = _inner_split(1000, 5)
        self.assertLess(fit[-1] + 5, tuning[0])
        contract = {"provenance": {"evidence": {"evidence": {"source_file_sha256": "a" * 64}}}}
        self.assertEqual(_source_digest(contract), "a" * 64)

    def test_validation_threshold_uses_execution_costs(self):
        forecast = np.log1p(np.full(60, 0.001))
        close = np.linspace(100, 105, len(forecast))
        dates = pd.date_range("2024-01-01", periods=len(close))
        threshold, scores = _tune_threshold(
            forecast, close, dates, horizon=1, cost_bps_per_side=100,
            financing_bps_per_observation=0, signal_mode="long_only",
            position_size=1, max_leverage=1,
        )
        self.assertIn(threshold, scores)
        self.assertEqual(threshold, max(scores, key=scores.get))

    def test_persisted_ridge_artifact_reproduces_inference(self):
        features = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [4.0, 3.0, 2.0, 1.0]})
        target = np.array([0.1, 0.2, -0.1, 0.05])
        expected, state = _ridge_fit_predict(features.iloc[:3], target[:3], features.iloc[3:])
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "ridge.json"
            artifact.write_text(json.dumps(state), encoding="utf-8")
            actual = predict_ridge_from_artifact(artifact, features.iloc[3:])
        np.testing.assert_allclose(actual, expected)


if __name__ == "__main__":
    unittest.main()
