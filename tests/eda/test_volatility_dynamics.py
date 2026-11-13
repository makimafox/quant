import unittest

import numpy as np
import pandas as pd

from quant.eda.features.volatility_dynamics import (
    AVAILABILITY_CLASS,
    build_volatility_dynamics_features,
    feature_definitions,
)


def _bars(log_ranges, *, symbol="XAUUSD"):
    ranges = np.asarray(log_ranges, dtype=float)
    return pd.DataFrame({
        "symbol": symbol,
        "trade_date": pd.date_range("2026-01-01", periods=len(ranges), freq="D"),
        "high": np.exp(ranges),
        "low": np.ones(len(ranges)),
        "price_status": "observed",
        "ohlc_valid": True,
    })


class VolatilityDynamicsTests(unittest.TestCase):
    def test_lag_one_log_range_correlation_formula_and_contract(self):
        bars = _bars([1, 2, 3, 4, 7])
        result = build_volatility_dynamics_features(bars, window=3)
        column = "log_range_autocorrelation_1_3"
        self.assertTrue(result[column].iloc[:3].isna().all())
        expected = np.corrcoef([1, 2, 3], [2, 3, 4])[0, 1]
        self.assertAlmostEqual(result[column].iloc[3], expected)
        self.assertEqual(feature_definitions(3)[0]["required_history"], 4)
        self.assertEqual(feature_definitions(3)[0]["availability_status"], AVAILABILITY_CLASS)

    def test_flat_and_insufficient_variation_windows_remain_missing(self):
        flat = _bars([1, 1, 1, 1, 1])
        result = build_volatility_dynamics_features(flat, window=3)
        self.assertTrue(result.iloc[:, 0].isna().all())

    def test_quality_or_missing_range_invalidates_every_dependent_window(self):
        bars = _bars([1, 2, 4, 3, 6, 5])
        bars.loc[2, "ohlc_valid"] = False
        result = build_volatility_dynamics_features(bars, window=3)
        self.assertTrue(result.iloc[:, 0].iloc[3:6].isna().all())

        bars = _bars([1, 2, 4, 3, 6, 5])
        bars.loc[2, "high"] = np.nan
        result = build_volatility_dynamics_features(bars, window=3)
        self.assertTrue(result.iloc[:, 0].iloc[3:6].isna().all())

    def test_multiple_symbols_are_independent_and_input_order_is_preserved(self):
        a = _bars([1, 2, 4, 3], symbol="XAUUSD")
        b = _bars([1, 4, 2, 3], symbol="XAGUSD")
        combined = pd.concat([a, b], ignore_index=True).iloc[[0, 4, 1, 5, 2, 6, 3, 7]].copy()
        combined.index = range(20, 28)
        result = build_volatility_dynamics_features(combined, window=2)
        self.assertEqual(result.index.tolist(), combined.index.tolist())
        self.assertTrue(result.iloc[:4, 0].isna().all())
        self.assertTrue(np.isfinite(result.iloc[4:, 0]).all())

    def test_future_row_mutation_does_not_change_prior_features(self):
        bars = _bars([1, 2, 5, 3, 8, 6, 10])
        original = build_volatility_dynamics_features(bars, window=3)
        changed = bars.copy()
        changed.loc[6, "high"] = np.exp(20)
        recomputed = build_volatility_dynamics_features(changed, window=3)
        pd.testing.assert_frame_equal(original.iloc[:6], recomputed.iloc[:6])

    def test_duplicate_or_nonchronological_dates_and_invalid_window_fail(self):
        bars = _bars([1, 2, 3, 4])
        duplicate = bars.copy()
        duplicate.loc[3, "trade_date"] = duplicate.loc[2, "trade_date"]
        with self.assertRaisesRegex(ValueError, "strictly increasing and unique"):
            build_volatility_dynamics_features(duplicate, window=2)
        with self.assertRaisesRegex(ValueError, "at least 2"):
            build_volatility_dynamics_features(bars, window=1)


if __name__ == "__main__":
    unittest.main()
