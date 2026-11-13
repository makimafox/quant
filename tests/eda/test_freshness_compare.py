from __future__ import annotations

import unittest

from quant.eda.freshness_compare import compare_warehouse_inventories


def inventory(*, snapshot: str, end_date: str, row_count: int, series_hash: str,
              identity_hash: str = "a" * 64, duplicate_count: int = 0,
              invalid_ohlc_count: int = 0) -> dict:
    return {
        "database_snapshot_id": snapshot,
        "read_only": True,
        "symbols": {
            "XAUUSD": {
                "date_start": "2025-01-01",
                "date_end": end_date,
                "row_count": row_count,
                "latest_row_ingested_at_utc": "2026-11-12T00:00:00+00:00",
                "identity_hash": identity_hash,
                "series_input_sha256": series_hash,
                "duplicate_count": duplicate_count,
                "invalid_ohlc_count": invalid_ohlc_count,
            }
        },
        "raw_rows_persisted": False,
    }


class FreshnessComparisonTests(unittest.TestCase):
    def test_reports_advanced_date_and_aggregate_deltas_without_price_values(self):
        before = inventory(snapshot="1:1:", end_date="2026-11-05", row_count=100,
                           series_hash="b" * 64)
        after = inventory(snapshot="2:2:", end_date="2026-11-06", row_count=101,
                          series_hash="c" * 64)

        result = compare_warehouse_inventories(before, after)

        symbol = result["symbols"]["XAUUSD"]
        self.assertEqual(result["status"], "OBSERVED_CHANGE")
        self.assertTrue(symbol["date_label_advanced"])
        self.assertEqual(symbol["row_count_delta"], 1)
        self.assertTrue(symbol["series_input_hash_changed"])
        self.assertEqual(symbol["classification"], "NEW_DATE_LABEL_AND_INPUT_CHANGE")
        self.assertNotIn("close", str(result))
        self.assertNotIn("volume", str(result))

    def test_reports_hash_change_without_inventing_its_cause(self):
        before = inventory(snapshot="1:1:", end_date="2026-11-05", row_count=100,
                           series_hash="b" * 64)
        after = inventory(snapshot="2:2:", end_date="2026-11-05", row_count=100,
                          series_hash="c" * 64)

        result = compare_warehouse_inventories(before, after)

        symbol = result["symbols"]["XAUUSD"]
        self.assertEqual(symbol["classification"], "INPUT_HASH_CHANGED_CAUSE_UNRESOLVED")
        self.assertFalse(symbol["date_label_advanced"])

    def test_reports_quality_and_identity_changes(self):
        before = inventory(snapshot="1:1:", end_date="2026-11-05", row_count=100,
                           series_hash="b" * 64)
        after = inventory(snapshot="2:2:", end_date="2026-11-05", row_count=100,
                          series_hash="b" * 64, identity_hash="d" * 64,
                          duplicate_count=1, invalid_ohlc_count=1)

        result = compare_warehouse_inventories(before, after)

        symbol = result["symbols"]["XAUUSD"]
        self.assertEqual(symbol["identity_hash_changed"], True)
        self.assertEqual(symbol["duplicate_count_delta"], 1)
        self.assertEqual(symbol["invalid_ohlc_count_delta"], 1)
        self.assertEqual(symbol["classification"], "IDENTITY_OR_QUALITY_CHANGED")

    def test_rejects_non_read_only_inputs(self):
        before = inventory(snapshot="1:1:", end_date="2026-11-05", row_count=100,
                           series_hash="b" * 64)
        after = inventory(snapshot="2:2:", end_date="2026-11-06", row_count=101,
                          series_hash="c" * 64)
        after["read_only"] = False

        with self.assertRaisesRegex(ValueError, "read-only"):
            compare_warehouse_inventories(before, after)


if __name__ == "__main__":
    unittest.main()
