import unittest

import pandas as pd

from quant.eda.features.ohlc_snapshot import (
    FEATURE_ID,
    calculate_close_location_snapshot,
)
from quant.eda.features.registry import build_candidate_features


def _row(**overrides):
    values = {
        "symbol": "XAUUSD",
        "trade_date": pd.Timestamp("2026-11-05"),
        "open": 100.0,
        "high": 110.0,
        "low": 90.0,
        "close": 105.0,
        "price_status": "observed",
        "ohlc_valid": True,
        "ingested_at": "2026-11-07T23:12:00+00:00",
        "source": "TradingView",
        "provider_symbol": "OANDA:XAUUSD",
        "source_exchange": "OANDA",
        "source_interval": "1d",
        "source_timestamp_th": "2026-11-05",
        "provider_timestamp_raw": "2026-11-05",
    }
    values.update(overrides)
    return pd.DataFrame([values])


class OhlcSnapshotFeatureTests(unittest.TestCase):
    def test_close_location_formula_and_lineage_are_reproducible(self):
        rows = _row()
        result = calculate_close_location_snapshot(rows)
        replay = calculate_close_location_snapshot(rows.copy())
        self.assertEqual(result["feature_id"], FEATURE_ID)
        self.assertEqual(result["feature_value"], 0.5)
        self.assertEqual(result["dependency_sha256"], replay["dependency_sha256"])
        self.assertEqual(result["dependencies"][0]["trade_date"], "2026-11-05")

    def test_registry_transform_is_bounded_and_keeps_undefined_ranges_missing(self):
        bars = pd.DataFrame({
            "high": [110.0, 100.0, 100.0],
            "low": [90.0, 90.0, 100.0],
            "close": [105.0, 92.5, 100.0],
        })
        feature = build_candidate_features(bars)["close_location_value"]
        self.assertEqual(feature.iloc[0], 0.5)
        self.assertEqual(feature.iloc[1], -0.5)
        self.assertTrue(pd.isna(feature.iloc[2]))

    def test_invalid_status_range_and_cardinality_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "observed status"):
            calculate_close_location_snapshot(_row(price_status="missing"))
        with self.assertRaisesRegex(ValueError, "contain open and close"):
            calculate_close_location_snapshot(_row(close=111.0))
        with self.assertRaisesRegex(ValueError, "observed status"):
            calculate_close_location_snapshot(_row(ohlc_valid="false"))
        with self.assertRaisesRegex(ValueError, "zero-width"):
            calculate_close_location_snapshot(_row(high=100.0, low=100.0, close=100.0))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            calculate_close_location_snapshot(pd.concat([_row(), _row()]))


if __name__ == "__main__":
    unittest.main()
