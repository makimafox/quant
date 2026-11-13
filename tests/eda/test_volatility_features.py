import unittest

import numpy as np
import pandas as pd

from quant.eda.features.volatility_features import (
    RESEARCH_STATUS,
    build_volatility_features,
    feature_definitions,
)


def _bars(close, *, symbol="XAUUSD", high_mult=np.exp(0.01), low_mult=np.exp(-0.01)):
    close = np.asarray(close, dtype=float)
    return pd.DataFrame({
        "symbol": symbol,
        "trade_date": pd.date_range("2026-01-01", periods=len(close), freq="D"),
        "open": close,
        "high": close * high_mult,
        "low": close * low_mult,
        "close": close,
    })


class VolatilityFeatureTests(unittest.TestCase):
    def test_formulas_and_warmup_are_correct(self):
        close = np.array([100.0, 101.0, 99.0, 100.0, 102.0])
        bars = _bars(close)
        features = build_volatility_features(bars, window=2)

        returns = np.diff(np.log(close))
        expected_rv = np.sqrt(np.square(returns[0:2]).sum())
        expected_parkinson = np.sqrt(0.02**2 / (4 * np.log(2)))
        expected_gk = np.sqrt(0.5 * 0.02**2)
        self.assertTrue(features["realized_volatility_2"].iloc[:2].isna().all())
        self.assertAlmostEqual(features["realized_volatility_2"].iloc[2], expected_rv)
        self.assertAlmostEqual(features["parkinson_volatility_2"].iloc[1], expected_parkinson)
        self.assertAlmostEqual(features["garman_klass_volatility_2"].iloc[1], expected_gk)
        self.assertEqual(features.attrs["research_status"], RESEARCH_STATUS)

    def test_multi_symbol_computation_does_not_cross_series_and_preserves_index(self):
        gold = _bars([100, 101, 102], symbol="XAUUSD")
        silver = _bars([50, 50.5, 49], symbol="XAGUSD")
        combined = pd.concat([gold, silver], ignore_index=True)
        # Interleave rows while keeping each instrument's chronology intact.
        combined = combined.iloc[[0, 3, 1, 4, 2, 5]].copy()
        combined.index = [10, 11, 12, 13, 14, 15]
        features = build_volatility_features(combined, window=2)
        self.assertEqual(features.index.tolist(), combined.index.tolist())
        self.assertTrue(features.loc[[10, 11], "realized_volatility_2"].isna().all())
        self.assertTrue(np.isfinite(features.loc[[14, 15], "realized_volatility_2"]).all())

    def test_future_mutation_does_not_change_prior_feature_rows(self):
        bars = _bars(np.linspace(100, 110, 8))
        original = build_volatility_features(bars, window=3)
        changed = bars.copy()
        changed.loc[7, ["open", "high", "low", "close"]] = [200, 210, 190, 205]
        recomputed = build_volatility_features(changed, window=3)
        pd.testing.assert_frame_equal(original.iloc[:7], recomputed.iloc[:7])

    def test_missing_inputs_keep_windows_missing_and_flat_gk_is_zero(self):
        bars = _bars([100, 101, 102, 103])
        bars.loc[2, "high"] = np.nan
        features = build_volatility_features(bars, window=2)
        self.assertTrue(np.isnan(features["parkinson_volatility_2"].iloc[2]))
        self.assertTrue(np.isnan(features["parkinson_volatility_2"].iloc[3]))

        flat = _bars([100, 100, 100])
        flat[["open", "high", "low", "close"]] = 100.0
        flat_features = build_volatility_features(flat, window=2)
        self.assertEqual(flat_features["garman_klass_volatility_2"].iloc[1], 0.0)
        self.assertEqual(flat_features["parkinson_volatility_2"].iloc[1], 0.0)

    def test_source_quality_flags_keep_invalid_rows_out_of_feature_windows(self):
        bars = _bars([100, 101, 102, 103])
        bars["price_status"] = "observed"
        bars["ohlc_valid"] = True
        bars.loc[2, "price_status"] = "invalid_close"
        bars.loc[3, "ohlc_valid"] = False
        features = build_volatility_features(bars, window=2)
        self.assertTrue(features["realized_volatility_2"].iloc[2:].isna().all())
        self.assertTrue(features["parkinson_volatility_2"].iloc[2:].isna().all())

    def test_bad_dates_or_incoherent_ohlc_fail_closed(self):
        bars = _bars([100, 101, 102])
        duplicate = bars.copy()
        duplicate.loc[2, "trade_date"] = duplicate.loc[1, "trade_date"]
        with self.assertRaisesRegex(ValueError, "strictly increasing and unique"):
            build_volatility_features(duplicate, window=2)

        out_of_order = bars.iloc[[0, 2, 1]].copy()
        with self.assertRaisesRegex(ValueError, "strictly increasing and unique"):
            build_volatility_features(out_of_order, window=2)

        incoherent = bars.copy()
        incoherent.loc[1, "high"] = incoherent.loc[1, "close"] - 1
        with self.assertRaisesRegex(ValueError, "coherent"):
            build_volatility_features(incoherent, window=2)

    def test_feature_contracts_describe_existing_families_and_timing_limit(self):
        contracts = feature_definitions(window=5)
        self.assertEqual([x["feature_id"] for x in contracts], [
            "realized_volatility_5", "parkinson_volatility_5", "garman_klass_volatility_5"
        ])
        self.assertTrue(all(x["research_status"] == "HISTORICAL_DESCRIPTIVE_ONLY" for x in contracts))
        self.assertEqual(contracts[0]["required_history"], 6)
        self.assertIn("previously", contracts[1]["prior_work"])

    def test_window_must_be_positive_integer(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            build_volatility_features(_bars([100, 101]), window=0)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            feature_definitions(window=True)


if __name__ == "__main__":
    unittest.main()
