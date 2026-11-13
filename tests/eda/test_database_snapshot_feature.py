import unittest

import numpy as np
import pandas as pd

from quant.eda.features.database_snapshot import (
    FEATURE_ID,
    build_live_snapshot_feature,
    calculate_snapshot_feature,
)


def _source_rows(close):
    return pd.DataFrame({
        "symbol": "XAUUSD",
        "trade_date": pd.date_range("2026-01-01", periods=len(close), freq="D"),
        "close": close,
        "price_status": "observed",
        "ohlc_valid": True,
        "ingested_at": "2026-11-07T00:00:00+00:00",
        "source": "test source",
        "provider_symbol": "TEST",
        "source_exchange": "TEST",
        "source_interval": "1d",
        "source_timestamp_th": "test date label",
        "provider_timestamp_raw": "test only",
    })


class DatabaseSnapshotFeatureTests(unittest.TestCase):
    def test_calculation_is_deterministic_and_uses_only_trailing_20_returns(self):
        close = np.geomspace(1800.0, 2100.0, 21)
        rows = _source_rows(close)
        first = calculate_snapshot_feature(rows)
        second = calculate_snapshot_feature(rows.copy())
        expected = np.sqrt(np.square(np.diff(np.log(close))).sum())
        self.assertEqual(first["feature_id"], FEATURE_ID)
        self.assertEqual(first["feature_value"], expected)
        self.assertEqual(first["dependency_sha256"], second["dependency_sha256"])
        self.assertEqual(len(first["dependencies"]), 21)

    def test_future_observation_does_not_enter_the_current_snapshot_feature(self):
        rows = _source_rows(np.geomspace(1800.0, 2100.0, 21))
        from quant.eda.features.registry import build_candidate_features

        original = build_candidate_features(pd.DataFrame({"close": rows["close"]}))
        extended = pd.concat([rows, _source_rows([9999.0]).assign(
            trade_date=pd.Timestamp("2027-01-01"))], ignore_index=True)
        after_future = build_candidate_features(pd.DataFrame({"close": extended["close"]}))
        self.assertEqual(original.loc[20, "realized_volatility_20"],
                         after_future.loc[20, "realized_volatility_20"])
        with self.assertRaisesRegex(ValueError, "exactly"):
            calculate_snapshot_feature(extended)

    def test_bad_source_quality_or_window_size_fails_closed(self):
        rows = _source_rows(np.geomspace(1800.0, 2100.0, 21))
        bad_status = rows.copy()
        bad_status.loc[10, "price_status"] = "missing"
        with self.assertRaisesRegex(ValueError, "observed"):
            calculate_snapshot_feature(bad_status)
        with self.assertRaisesRegex(ValueError, "exactly"):
            calculate_snapshot_feature(rows.iloc[1:])

        mixed_source = rows.copy()
        mixed_source.loc[0, "source"] = "different source"
        with self.assertRaisesRegex(ValueError, "consistent"):
            calculate_snapshot_feature(mixed_source)

    def test_live_warehouse_snapshot_has_lineage_and_reproduces_feature(self):
        artifact = build_live_snapshot_feature()
        replay_rows = pd.DataFrame(artifact["dependencies"])
        replay = calculate_snapshot_feature(replay_rows)
        self.assertEqual(artifact["feature_value"], replay["feature_value"])
        self.assertEqual(artifact["dependency_sha256"], replay["dependency_sha256"])
        self.assertEqual(artifact["database"], "quant_warehouse")
        self.assertTrue(artifact["transaction_read_only"])
        self.assertEqual(artifact["feature_available_at"], artifact["decision_time"])
        self.assertEqual(len(artifact["dependencies"]), 21)
        self.assertEqual(artifact["research_status"],
                         "ENGINEERED_FEATURE; snapshot-scoped; not statistically or model validated")


if __name__ == "__main__":
    unittest.main()
