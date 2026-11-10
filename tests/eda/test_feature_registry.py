import json
import unittest

import numpy as np
import pandas as pd

from quant.eda.features import FEATURE_REGISTRY, build_candidate_features, feature_catalog


class FeatureRegistryTests(unittest.TestCase):
    def test_hand_calculated_one_period_log_return(self):
        bars = pd.DataFrame({"close": [100.0, 110.0]}, index=pd.RangeIndex(2))
        result = build_candidate_features(bars)
        self.assertAlmostEqual(result.loc[1, "log_return_1"], np.log(1.1))

    def test_hand_calculated_multi_period_trend_and_volatility_features(self):
        # Unequal price changes make each expected value independently visible.
        close = np.array([100.0 + i * i + 2 * i for i in range(31)])
        bars = pd.DataFrame({"close": close}, index=pd.RangeIndex(len(close)))
        result = build_candidate_features(bars)
        returns = np.diff(np.log(close))
        end = len(close) - 1
        recent_20_returns = returns[-20:]

        self.assertAlmostEqual(result.loc[end, "log_return_5"],
                               np.log(close[-1] / close[-6]))
        self.assertAlmostEqual(result.loc[end, "momentum_20"],
                               close[-1] / close[-21] - 1)
        self.assertAlmostEqual(result.loc[end, "sma_gap_20"],
                               close[-1] / np.mean(close[-20:]) - 1)
        self.assertAlmostEqual(result.loc[end, "realized_volatility_20"],
                               np.sqrt(np.sum(recent_20_returns ** 2)))
        self.assertAlmostEqual(result.loc[end, "return_zscore_20"],
                               (recent_20_returns[-1] - np.mean(recent_20_returns)) /
                               np.std(recent_20_returns, ddof=1))

    def test_hand_calculated_unbiased_rolling_skew_and_excess_kurtosis(self):
        close = np.array([100.0 + i * i + 2 * i for i in range(81)])
        result = build_candidate_features(pd.DataFrame({"close": close}))
        window = np.diff(np.log(close))[-60:]
        centered = window - np.mean(window)
        second_moment = np.mean(centered ** 2)
        third_moment = np.mean(centered ** 3)
        fourth_moment = np.mean(centered ** 4)
        n = len(window)
        expected_skew = (np.sqrt(n * (n - 1)) / (n - 2) *
                         third_moment / second_moment ** 1.5)
        biased_excess_kurtosis = fourth_moment / second_moment ** 2 - 3
        expected_excess_kurtosis = ((n - 1) / ((n - 2) * (n - 3)) *
                                    ((n + 1) * biased_excess_kurtosis + 6))

        self.assertAlmostEqual(result.iloc[-1]["return_skew_60"], expected_skew)
        self.assertAlmostEqual(result.iloc[-1]["return_excess_kurtosis_60"],
                               expected_excess_kurtosis)

    def test_future_perturbation_does_not_change_earlier_features(self):
        rng = np.random.default_rng(20261106)
        returns = rng.normal(0.0, 0.01, 240)
        close = 1800.0 * np.exp(np.cumsum(returns))
        bars = pd.DataFrame({"close": close}, index=pd.RangeIndex(len(close)))
        perturb_at = 180
        changed = bars.copy()
        changed.loc[perturb_at:, "close"] *= 10
        left = build_candidate_features(bars)
        right = build_candidate_features(changed)
        enabled = [name for name, definition in FEATURE_REGISTRY.items()
                   if definition.eligible_for_predictive_screening]
        self.assertTrue(left.loc[150:perturb_at - 1, enabled].notna().any().all())
        for feature_id in enabled:
            definition = FEATURE_REGISTRY[feature_id]
            self.assertIsNotNone(definition.dependency_offsets, feature_id)
            first_value_row = int(np.flatnonzero(left[feature_id].notna().to_numpy())[0])
            first_dependency_row = -min(definition.dependency_offsets)
            self.assertEqual(first_value_row, first_dependency_row, feature_id)
        pd.testing.assert_frame_equal(left.iloc[:perturb_at], right.iloc[:perturb_at])

    def test_nonpositive_close_and_unsorted_index_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            build_candidate_features(pd.DataFrame({"close": [1.0, 0.0]}))
        with self.assertRaisesRegex(ValueError, "chronological"):
            build_candidate_features(pd.DataFrame({"close": [1.0, 2.0]}, index=[1, 0]))

    def test_catalog_has_lineage_and_disables_source_dependent_range(self):
        catalog = {record["feature_id"]: record for record in feature_catalog()}
        self.assertEqual(set(catalog), set(FEATURE_REGISTRY))
        self.assertEqual(FEATURE_REGISTRY["sma_gap_20"].semantic_version, "1.0.1")
        self.assertEqual(FEATURE_REGISTRY["drawdown_20"].semantic_version, "1.0.1")
        for feature_id in ("sma_gap_20", "drawdown_20"):
            definition = FEATURE_REGISTRY[feature_id]
            self.assertEqual(definition.minimum_history, 20)
            self.assertEqual(definition.dependency_offsets, tuple(range(-19, 1)))
        autocorr = FEATURE_REGISTRY["return_autocorrelation_1_60"]
        self.assertEqual(autocorr.semantic_version, "1.0.1")
        self.assertEqual(autocorr.minimum_history, 61)
        self.assertEqual(autocorr.dependency_offsets, tuple(range(-60, 1)))
        self.assertEqual(FEATURE_REGISTRY["range_ratio"].dependency_offsets, (0,))
        self.assertTrue(catalog["log_return_1"]["lineage"])
        self.assertFalse(catalog["range_ratio"]["eligible_for_predictive_screening"])
        self.assertFalse(catalog["ema_gap_20"]["eligible_for_predictive_screening"])
        self.assertIsNone(catalog["ema_gap_20"]["dependency_offsets"])
        self.assertFalse(catalog["ewma_volatility_20"]["eligible_for_predictive_screening"])
        for feature in ("weekday_sin", "weekday_cos", "elapsed_calendar_days_since_prior_bar",
                        "cross_asset_return_spread", "macro_release_value", "cot_vintage_change"):
            self.assertFalse(catalog[feature]["eligible_for_predictive_screening"])
        self.assertEqual(catalog["volatility_regime_ratio_20_60"]["lookback"], 60)

    def test_phase9_catalog_records_decision_known_at_failure_modes_and_fixed_grids(self):
        records = feature_catalog()
        self.assertEqual(records, feature_catalog())
        self.assertEqual(json.dumps(records, sort_keys=True, allow_nan=False),
                         json.dumps(feature_catalog(), sort_keys=True, allow_nan=False))
        catalog = {record["feature_id"]: record for record in records}
        for record in catalog.values():
            self.assertIn("decision_time_rule", record)
            self.assertIn("known_at_rule", record)
            self.assertEqual(record["known_at_status"], "ASSUMED")
            self.assertIn("authenticated", record["availability_assumption"])
            self.assertTrue(record["expected_failure_modes"])
            self.assertTrue(record["parameter_grid"])
            self.assertIn("Missing or incomplete bars", record["expected_failure_modes"][0])

        self.assertEqual(catalog["log_return_5"]["parameter_grid"], {"lag_rows": [5]})
        self.assertEqual(catalog["variance_ratio_5_60"]["parameter_grid"], {
            "aggregation_rows": [5], "variance_window_rows": [60],
        })
        for feature_id in ("cross_asset_return_spread", "macro_release_value", "cot_vintage_change"):
            self.assertFalse(catalog[feature_id]["eligible_for_predictive_screening"])
            self.assertEqual(catalog[feature_id]["known_at_status"], "ASSUMED")

    def test_tail_and_serial_features_match_hand_calculated_trailing_windows(self):
        returns = np.tile([0.01, -0.02, 0.03, -0.01], 20)
        close = 100.0 * np.exp(np.r_[0.0, np.cumsum(returns)])
        bars = pd.DataFrame({"close": close}, index=pd.RangeIndex(len(close)))
        result = build_candidate_features(bars)
        end = len(result) - 1
        one_step = np.diff(np.log(close))
        last_20 = one_step[-20:]
        last_60 = one_step[-60:]
        self.assertAlmostEqual(result.loc[end, "downside_semivolatility_20"],
                               np.sqrt(np.mean(np.minimum(last_20, 0) ** 2)))
        self.assertAlmostEqual(result.loc[end, "absolute_return_q95_60"],
                               np.quantile(np.abs(last_60), 0.95))
        self.assertAlmostEqual(result.loc[end, "return_autocorrelation_1_60"],
                               np.corrcoef(last_60[1:], last_60[:-1])[0, 1])
        five_sum = pd.Series(one_step).rolling(5, min_periods=5).sum().iloc[-60:]
        expected_vr = five_sum.var(ddof=1) / (5 * pd.Series(last_60).var(ddof=1))
        self.assertAlmostEqual(result.loc[end, "variance_ratio_5_60"], expected_vr)
        self.assertAlmostEqual(result.loc[end, "drawdown_20"],
                               close[-1] / np.max(close[-20:]) - 1)
        self.assertAlmostEqual(result.loc[end, "volatility_regime_ratio_20_60"],
                               np.sqrt(np.mean(last_20**2) / np.mean(last_60**2)))

    def test_timestamp_descriptors_are_causal_and_explicitly_descriptive(self):
        index = pd.date_range("2024-01-01", periods=12, freq="B", tz="UTC")
        bars = pd.DataFrame({"close": np.arange(100.0, 112.0)}, index=index)
        features = build_candidate_features(bars)
        shifted_index = index + pd.Timedelta(days=1)
        shifted = build_candidate_features(pd.DataFrame({"close": bars["close"].to_numpy()}, index=shifted_index))
        self.assertNotEqual(features["weekday_cos"].iloc[0], shifted["weekday_cos"].iloc[0])
        self.assertTrue(pd.isna(features["elapsed_calendar_days_since_prior_bar"].iloc[0]))
        self.assertEqual(features["elapsed_calendar_days_since_prior_bar"].iloc[1], 1.0)
        future_changed = bars.copy()
        future_changed.index = index[:8].append(index[8:] + pd.Timedelta(hours=1))
        original = build_candidate_features(bars)
        changed = build_candidate_features(future_changed)
        pd.testing.assert_frame_equal(original.iloc[:8].reset_index(drop=True),
                                      changed.iloc[:8].reset_index(drop=True))

    def test_long_window_features_preserve_warmup_and_zero_variance(self):
        short = build_candidate_features(pd.DataFrame({"close": np.arange(1.0, 20.0)}))
        self.assertTrue(short["return_skew_60"].isna().all())
        flat = build_candidate_features(pd.DataFrame({"close": np.full(80, 100.0)}))
        self.assertTrue(flat["variance_ratio_5_60"].isna().all())
        self.assertTrue(flat["return_zscore_20"].isna().all())


if __name__ == "__main__":
    unittest.main()
