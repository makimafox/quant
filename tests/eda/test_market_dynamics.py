import unittest

import math
import pandas as pd

from quant.eda.features.market_dynamics import (
    AVAILABILITY_CLASS,
    build_market_dynamics_features,
    feature_definitions,
)


def _bars(rows, *, symbol="XAUUSD"):
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    frame.insert(0, "trade_date", pd.date_range("2026-01-01", periods=len(frame)))
    frame.insert(1, "symbol", symbol)
    frame["price_status"] = "observed"
    frame["ohlc_valid"] = True
    return frame


class MarketDynamicsTests(unittest.TestCase):
    def test_body_fraction_and_open_to_prior_close_formulas(self):
        bars = _bars([
            [10.0, 14.0, 8.0, 12.0],
            [12.0, 14.0, 8.0, 9.0],
            [11.0, 14.0, 8.0, 14.0],
        ])
        features = build_market_dynamics_features(bars)
        self.assertAlmostEqual(features.iloc[0]["candle_body_range_fraction"], 2 / 6)
        self.assertAlmostEqual(features.iloc[1]["candle_body_range_fraction"], -3 / 6)
        self.assertAlmostEqual(features.iloc[2]["candle_body_range_fraction"], 3 / 6)
        self.assertTrue(pd.isna(features.iloc[0]["open_to_prior_close_log_change"]))
        self.assertAlmostEqual(features.iloc[1]["open_to_prior_close_log_change"], 0.0)
        self.assertAlmostEqual(features.iloc[2]["open_to_prior_close_log_change"], math.log(11 / 9))

    def test_zero_range_missing_status_and_invalid_ohlc_preserve_rows_as_nan(self):
        bars = _bars([
            [10.0, 10.0, 10.0, 10.0],
            [10.0, 12.0, 9.0, 11.0],
            [10.0, 12.0, 9.0, 11.0],
        ])
        bars.loc[1, "price_status"] = "missing"
        bars.loc[2, "ohlc_valid"] = False
        features = build_market_dynamics_features(bars)
        self.assertTrue(features.iloc[0].isna().all())
        self.assertTrue(features.iloc[1:].isna().all().all())

    def test_interleaved_symbols_compute_independently_and_keep_index(self):
        first = _bars([[10, 14, 8, 12], [12, 14, 8, 9]], symbol="XAUUSD")
        second = _bars([[20, 24, 18, 22], [22, 24, 18, 23]], symbol="XAGUSD")
        combined = pd.concat([first, second], ignore_index=True).iloc[[0, 2, 1, 3]].copy()
        combined.index = [21, 22, 23, 24]
        features = build_market_dynamics_features(combined)
        self.assertEqual(features.index.tolist(), combined.index.tolist())
        self.assertAlmostEqual(features.loc[21, "candle_body_range_fraction"], 2 / 6)
        self.assertAlmostEqual(features.loc[22, "candle_body_range_fraction"], 2 / 6)
        self.assertAlmostEqual(features.loc[23, "candle_body_range_fraction"], -3 / 6)
        self.assertAlmostEqual(features.loc[24, "candle_body_range_fraction"], 1 / 6)
        self.assertTrue(pd.isna(features.loc[21, "open_to_prior_close_log_change"]))
        self.assertTrue(pd.isna(features.loc[22, "open_to_prior_close_log_change"]))
        self.assertAlmostEqual(features.loc[23, "open_to_prior_close_log_change"], 0.0)
        self.assertAlmostEqual(features.loc[24, "open_to_prior_close_log_change"], 0.0)

    def test_future_rows_do_not_change_prior_single_bar_features(self):
        history = _bars([[10, 14, 8, 12], [12, 14, 8, 9]])
        extended = pd.concat([history, _bars([[9, 12, 8, 11]]).assign(
            trade_date=pd.Timestamp("2026-01-03")
        )], ignore_index=True)
        before = build_market_dynamics_features(history)
        after = build_market_dynamics_features(extended)
        pd.testing.assert_frame_equal(before, after.iloc[: len(history)].reset_index(drop=True))

    def test_rejects_bad_order_duplicate_dates_and_incoherent_observed_ohlc(self):
        bars = _bars([[10, 14, 8, 12], [12, 14, 8, 9]])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            build_market_dynamics_features(bars.iloc[::-1].reset_index(drop=True))
        duplicate = bars.copy()
        duplicate.loc[1, "trade_date"] = duplicate.loc[0, "trade_date"]
        with self.assertRaisesRegex(ValueError, "unique"):
            build_market_dynamics_features(duplicate)
        incoherent = bars.copy()
        incoherent.loc[0, "high"] = 11.0
        with self.assertRaisesRegex(ValueError, "positive and coherent"):
            build_market_dynamics_features(incoherent)

    def test_contracts_declare_native_source_formula_and_descriptive_status(self):
        contracts = feature_definitions()
        self.assertEqual([item["feature_id"] for item in contracts], [
            "candle_body_range_fraction", "open_to_prior_close_log_change"
        ])
        for i, contract in enumerate(contracts):
            self.assertEqual(contract["dataset_id"], "public.market_prices")
            self.assertEqual(contract["lookback"], i)
            self.assertEqual(contract["required_history"], i + 1)
            self.assertEqual(contract["availability_class"], AVAILABILITY_CLASS)
            self.assertFalse(contract["predictive_eligible"])
        self.assertIn("open_t", contracts[0]["formula"])
        self.assertIn("close_(t-1)", contracts[1]["formula"])
        self.assertTrue({"high", "low", "ohlc_valid"}.issubset(contracts[1]["source_columns"]))


if __name__ == "__main__":
    unittest.main()
