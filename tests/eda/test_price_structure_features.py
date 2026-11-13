import unittest

import numpy as np
import pandas as pd

from quant.eda.features.price_structure import (
    AVAILABILITY_CLASS,
    build_price_structure_features,
    price_structure_feature_definitions,
)


class PriceStructureFeatureTests(unittest.TestCase):
    def test_monotonic_path_has_full_efficiency_and_directional_balance(self):
        bars = pd.DataFrame({
            "trade_date": pd.date_range("2026-01-01", periods=3),
            "symbol": "XAUUSD",
            "close": [100.0, 110.0, 121.0],
        })
        result = build_price_structure_features(bars, lookback=2)
        self.assertTrue(np.isnan(result.iloc[0, 0]))
        self.assertEqual(result.iloc[2, 0], 1.0)
        self.assertEqual(result.iloc[2, 1], 1.0)

    def test_reversal_and_zero_path_have_defined_edge_behavior(self):
        bars = pd.DataFrame({
            "trade_date": pd.date_range("2026-01-01", periods=5),
            "close": [100.0, 110.0, 100.0, 100.0, 100.0],
        })
        result = build_price_structure_features(bars, lookback=2)
        self.assertAlmostEqual(result.iloc[2, 0], 0.0)
        self.assertAlmostEqual(result.iloc[2, 1], 0.0)
        self.assertTrue(np.isnan(result.iloc[4, 0]))
        self.assertEqual(result.iloc[4, 1], 0.0)

    def test_symbols_are_independent_even_when_rows_are_interleaved(self):
        bars = pd.DataFrame({
            "trade_date": pd.to_datetime([
                "2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02",
                "2026-01-03", "2026-01-03",
            ]),
            "symbol": ["A", "B", "A", "B", "A", "B"],
            "close": [100.0, 50.0, 110.0, 45.0, 121.0, 40.5],
        }, index=[10, 11, 12, 13, 14, 15])
        result = build_price_structure_features(bars, lookback=2)
        self.assertEqual(result.index.tolist(), bars.index.tolist())
        self.assertEqual(result.loc[14, "price_path_efficiency_2"], 1.0)
        self.assertEqual(result.loc[15, "price_path_efficiency_2"], 1.0)
        self.assertEqual(result.loc[14, "price_directional_balance_2"], 1.0)
        self.assertEqual(result.loc[15, "price_directional_balance_2"], -1.0)

    def test_future_rows_do_not_change_past_feature_values(self):
        history = pd.DataFrame({
            "trade_date": pd.date_range("2026-01-01", periods=4),
            "symbol": "XAUUSD",
            "close": [100.0, 102.0, 101.0, 104.0],
        })
        extended = pd.concat([history, pd.DataFrame({
            "trade_date": [pd.Timestamp("2026-01-05")],
            "symbol": ["XAUUSD"],
            "close": [50.0],
        })], ignore_index=True)
        before = build_price_structure_features(history, lookback=2)
        after = build_price_structure_features(extended, lookback=2)
        pd.testing.assert_frame_equal(before, after.iloc[: len(history)].reset_index(drop=True))

    def test_missing_and_invalid_inputs_fail_closed_or_propagate_missing(self):
        bars = pd.DataFrame({
            "trade_date": pd.date_range("2026-01-01", periods=4),
            "close": [100.0, 101.0, np.nan, 103.0],
        })
        out = build_price_structure_features(bars, lookback=2)
        self.assertTrue(out.iloc[2:].isna().all().all())
        with self.assertRaisesRegex(ValueError, "positive"):
            build_price_structure_features(bars.assign(close=[100.0, 101.0, 0.0, 103.0]))
        with self.assertRaisesRegex(ValueError, "chronological"):
            build_price_structure_features(bars.iloc[::-1].reset_index(drop=True))
        with self.assertRaisesRegex(ValueError, "unique"):
            build_price_structure_features(pd.concat([bars, bars.iloc[[0]]], ignore_index=True))

    def test_contract_exposes_formula_dependencies_and_historical_status(self):
        definitions = price_structure_feature_definitions(lookback=5)
        self.assertEqual(len(definitions), 2)
        for definition in definitions:
            self.assertEqual(definition["lookback"], 5)
            self.assertEqual(definition["required_history"], 6)
            self.assertEqual(definition["availability_class"], AVAILABILITY_CLASS)
            self.assertFalse(definition["predictive_eligible"])
            self.assertEqual(definition["dependency_offsets"], list(range(-5, 1)))


if __name__ == "__main__":
    unittest.main()
