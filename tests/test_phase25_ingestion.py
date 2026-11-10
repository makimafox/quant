"""Synthetic regressions for Phase 25 market retention and freshness reporting."""

from datetime import datetime, timezone
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from quant.data.pipeline.clean_pipeline import _market_source_windows
from quant.eda.multi_asset_forward_workflow import (
    DEFAULT_PROTOCOL, build_freshness_status, check, status as forward_status,
)
from quant.eda.multi_asset_identity import KNOWN_MARKET_SYMBOLS, identity_from_observed_labels


class MarketWindowTests(unittest.TestCase):
    def test_market_source_windows_keep_each_symbol_latest_label(self):
        rows = pd.DataFrame({
            "symbol": ["XAUUSD", "XAUUSD", "^GSPC", "^GSPC"],
            "trade_date": ["2025-11-06", "2025-11-07", "2025-11-07", "2025-11-10"],
            "close": [1.0, 2.0, 3.0, 4.0],
        })

        retained, windows = _market_source_windows(rows, years=1)

        self.assertEqual(retained.groupby("symbol")["trade_date"].max().to_dict(), {
            "XAUUSD": "2025-11-07", "^GSPC": "2025-11-10"})
        self.assertEqual(windows["XAUUSD"]["window_end"], "2025-11-07")
        self.assertEqual(windows["^GSPC"]["window_end"], "2025-11-10")
        self.assertEqual(windows["XAUUSD"]["rows"], 2)


class FreshnessStatusTests(unittest.TestCase):
    def test_unknown_clocks_calendar_and_quarantine_are_explicit(self):
        xau = identity_from_observed_labels(
            canonical_symbol="XAUUSD", source="tradingview",
            provider_symbol="OANDA:XAUUSD", source_interval="1d")
        xag = identity_from_observed_labels(
            canonical_symbol="XAGUSD", source="tradingview",
            provider_symbol="OANDA:XAGUSD", source_interval="1d")
        snapshot = SimpleNamespace(
            quality_by_symbol={
                "XAUUSD": {"status": "ELIGIBLE_EXPLORATORY", "date_end": "2026-11-05",
                           "latest_row_ingested_at_utc": "2026-11-07T23:12:00+00:00"},
                "XAGUSD": {"status": "QUARANTINED_ANOMALY", "date_end": "2026-11-05",
                           "latest_row_ingested_at_utc": "2026-11-07T23:12:01+00:00"},
            },
            contracts={"XAUUSD": xau, "XAGUSD": xag},
            metadata={"database_snapshot_id": "774:774:"},
        )
        guarded = {
            "XAUUSD": {"forecast_readiness": "DELAYED_ORIGIN"},
            "XAGUSD": {"forecast_readiness": "QUARANTINED_ANOMALY"},
        }

        status = build_freshness_status(
            snapshot, guarded, datetime(2026, 11, 8, 14, 43, tzinfo=timezone.utc))
        gold = status["assets"]["XAUUSD"]
        silver = status["assets"]["XAGUSD"]
        self.assertIsNone(gold["latest_verified_complete_time"])
        self.assertEqual(gold["clock_confidence"], "UNKNOWN")
        self.assertEqual(gold["calendar_basis"], "UNKNOWN")
        self.assertIsNone(gold["expected_missing_bars"])
        self.assertFalse(gold["forecast_commit_eligible"])
        self.assertEqual(gold["last_ingested_at_utc"], "2026-11-07T23:12:00+00:00")
        self.assertTrue(silver["xagusd_quarantined"])
        self.assertIn("XAGUSD_UNRESOLVED_ANOMALY_QUARANTINE", silver["reason_codes"])
        self.assertFalse(status["target_labels_read"])
        self.assertFalse(status["raw_rows_persisted"])
        self.assertNotIn("close", str(status))

    def test_check_succeeds_without_creating_missing_phase24_ledger(self):
        quality = {}
        contracts = {}
        for symbol, expected in KNOWN_MARKET_SYMBOLS.items():
            contracts[symbol] = identity_from_observed_labels(
                canonical_symbol=symbol, source=expected["source"],
                provider_symbol=(expected["provider_symbol"] if not expected["provider_symbol"].startswith("UNVERIFIED")
                                 else "not_supplied"),
                source_interval=(expected["interval"] if not expected["interval"].startswith("UNVERIFIED")
                                 else "not_supplied"))
            quality[symbol] = {
                "status": "QUARANTINED_ANOMALY" if symbol == "XAGUSD" else "ELIGIBLE_EXPLORATORY",
                "row_count": 10, "date_start": "2026-10-01", "date_end": "2026-11-05",
                "latest_row_ingested_at_utc": "2026-11-07T23:12:00+00:00",
            }
        snapshot = SimpleNamespace(
            quality_by_symbol=quality, contracts=contracts,
            metadata={"database_snapshot_id": "fixture-snapshot", "target_labels_read": False})
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "phase24-does-not-exist.sqlite"
            result = check(protocol_path=DEFAULT_PROTOCOL, ledger_path=ledger,
                           reader=lambda: snapshot,
                           now=lambda: datetime(2026, 11, 8, 14, 43, tzinfo=timezone.utc))
            self.assertEqual(result["status"], "OK")
            self.assertFalse(ledger.exists())
            self.assertFalse(result["phase24_ledger"]["exists"])
            self.assertFalse(result["target_labels_read"])
            self.assertFalse(result["freshness_status"]["assets"]["XAGUSD"]["forecast_commit_eligible"])
            status_result = forward_status(
                protocol_path=DEFAULT_PROTOCOL, ledger_path=ledger,
                reader=lambda: snapshot,
                now=lambda: datetime(2026, 11, 8, 14, 43, tzinfo=timezone.utc))
            self.assertFalse(ledger.exists())
            self.assertFalse(status_result["ledger"]["exists"])


if __name__ == "__main__":
    unittest.main()
