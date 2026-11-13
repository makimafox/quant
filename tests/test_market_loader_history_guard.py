"""Synthetic tests for the market-history append guard; no database access."""

import sqlite3
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from quant.data.pipeline.db_loader import MARKET_COLUMNS, WarehouseLoader


def market_row(trade_date, *, close=101.0, ingested_at="new-fetch",
               symbol="XAUUSD", source="tradingview",
               provider_symbol="OANDA:XAUUSD", source_interval="1d"):
    return {
        "trade_date": pd.Timestamp(trade_date).date(), "symbol": symbol,
        "open": 100.0, "high": max(102.0, close), "low": 99.0, "close": close,
        "adj_close": close, "volume": 10, "price_status": "observed",
        "ohlc_valid": True, "volume_status": "observed",
        "source_timestamp_th": pd.Timestamp(trade_date).strftime("%Y-%m-%dT00:00:00+0700"),
        "ingested_at": ingested_at, "provider_timestamp_raw": str(trade_date),
        "provider_symbol": provider_symbol,
        "source_exchange": "OANDA" if source == "tradingview" else "not_supplied",
        "source_interval": source_interval,
        "source": source,
    }


def frame(*rows):
    return pd.DataFrame(rows, columns=MARKET_COLUMNS)


class MarketHistoryGuardTests(unittest.TestCase):
    def test_identical_replay_is_noop_and_keeps_original_ingest_time(self):
        old = frame(market_row("2026-11-05", ingested_at="first-fetch"))
        replay = frame(market_row("2026-11-05", ingested_at="later-fetch"))

        merged, additions = WarehouseLoader._reconcile_market_history(old, replay)

        self.assertEqual(len(merged), 1)
        self.assertTrue(additions.empty)
        self.assertEqual(merged.iloc[0]["ingested_at"], "first-fetch")

    def test_substantive_or_source_revision_fails_closed(self):
        old = frame(market_row("2026-11-05"))
        revised_value = frame(market_row("2026-11-05", close=103.0))
        revised_source = frame(market_row("2026-11-05"))
        revised_source.loc[0, "provider_symbol"] = "OTHER:XAUUSD"

        for incoming in (revised_value, revised_source):
            with self.subTest(source=incoming.iloc[0]["provider_symbol"]):
                with self.assertRaisesRegex(ValueError, "market history conflict"):
                    WarehouseLoader._reconcile_market_history(old, incoming)

    def test_subset_window_retains_old_keys_and_adds_valid_new_key(self):
        old = frame(market_row("2026-11-04", ingested_at="old"),
                    market_row("2026-11-05", ingested_at="old"))
        incoming = frame(market_row("2026-11-05", ingested_at="replay"),
                         market_row("2026-11-06", ingested_at="new"))

        merged, additions = WarehouseLoader._reconcile_market_history(old, incoming)

        self.assertEqual([str(d) for d in merged["trade_date"]],
                         ["2026-11-04", "2026-11-05", "2026-11-06"])
        self.assertEqual(len(additions), 1)
        self.assertEqual(additions.iloc[0]["trade_date"], pd.Timestamp("2026-11-06").date())
        self.assertEqual(merged.loc[merged.trade_date == pd.Timestamp("2026-11-05").date(),
                                    "ingested_at"].iloc[0], "old")

    def test_volume_only_revisions_are_audited_while_old_rows_remain_unchanged(self):
        old = frame(market_row("2026-11-05", ingested_at="stored-fetch", close=101.0))
        incoming = frame(
            market_row("2026-11-05", ingested_at="new-fetch", close=101.0),
            market_row("2026-11-06", ingested_at="new-fetch", close=102.0),
        )
        incoming.loc[0, "volume"] = 900
        revisions = []

        with self.assertRaisesRegex(ValueError, "market history conflict"):
            WarehouseLoader._reconcile_market_history(old, incoming)

        merged, additions = WarehouseLoader._reconcile_market_history(
            old, incoming, allow_volume_revisions=True, revision_events=revisions)

        self.assertEqual(len(additions), 1)
        self.assertEqual(additions.iloc[0]["trade_date"], pd.Timestamp("2026-11-06").date())
        prior = merged.loc[merged["trade_date"].eq(pd.Timestamp("2026-11-05").date())].iloc[0]
        self.assertEqual(prior["volume"], 10)
        self.assertEqual(prior["ingested_at"], "stored-fetch")
        self.assertEqual(len(revisions), 1)
        self.assertEqual(revisions[0]["key"], {"symbol": "XAUUSD", "trade_date": "2026-11-05"})
        self.assertEqual(revisions[0]["field_changes"], {"volume": {"stored": 10, "incoming": 900}})

    def test_revision_audit_is_append_only_hash_chained_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "revision_events.jsonl"
            first = WarehouseLoader._append_revision_audit_event(path, {"event_type": "observed", "value": 1})
            second = WarehouseLoader._append_revision_audit_event(path, {"event_type": "observed", "value": 2})
            events = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([event["sequence"] for event in events], [1, 2])
            self.assertEqual(second["previous_event_sha256"], first["event_sha256"])
            self.assertEqual(len(events), 2)

            events[0]["value"] = 99
            path.write_text("\n".join(json.dumps(event) for event in events) + "\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                WarehouseLoader._append_revision_audit_event(path, {"event_type": "observed", "value": 3})

    def test_legacy_unknown_identity_replay_does_not_rewrite_old_row(self):
        old = frame(market_row("2026-11-05", ingested_at="old"))
        for column in ("provider_timestamp_raw", "provider_symbol", "source_exchange", "source_interval"):
            old.loc[0, column] = "not_supplied"
        replay = frame(market_row("2026-11-05", ingested_at="new-fetch"))

        merged, additions = WarehouseLoader._reconcile_market_history(old, replay)

        self.assertTrue(additions.empty)
        self.assertEqual(merged.loc[0, "ingested_at"], "old")
        self.assertTrue(merged.loc[0, ["provider_symbol", "source_interval"]].eq("not_supplied").all())

    def test_yfinance_new_request_echo_is_added_without_rewriting_legacy_rows(self):
        legacy = frame(market_row("2026-11-05", ingested_at="legacy",
            symbol="^GSPC", source="yfinance", provider_symbol="not_supplied",
            source_interval="not_supplied"))
        incoming = frame(
            market_row("2026-11-05", ingested_at="replay", symbol="^GSPC", source="yfinance",
                provider_symbol="REQUEST_ECHO:^GSPC", source_interval="REQUEST_ECHO:1d"),
            market_row("2026-11-06", ingested_at="new", symbol="^GSPC", source="yfinance",
                provider_symbol="REQUEST_ECHO:^GSPC", source_interval="REQUEST_ECHO:1d"),
        )

        merged, additions = WarehouseLoader._reconcile_market_history(legacy, incoming)

        self.assertEqual(len(additions), 1)
        self.assertEqual(additions.iloc[0]["provider_symbol"], "REQUEST_ECHO:^GSPC")
        self.assertEqual(additions.iloc[0]["source_interval"], "REQUEST_ECHO:1d")
        old = merged.loc[merged["trade_date"].eq(pd.Timestamp("2026-11-05").date())].iloc[0]
        self.assertEqual(old["ingested_at"], "legacy")
        self.assertEqual(old["provider_symbol"], "not_supplied")
        self.assertEqual(old["source_interval"], "not_supplied")

    def test_new_rows_reject_missing_provider_symbol_or_interval(self):
        for column, value in (("provider_symbol", "not_supplied"),
                              ("source_interval", "not_supplied")):
            incoming = frame(market_row("2026-11-06"))
            incoming.loc[0, column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, f"explicit {column}"):
                WarehouseLoader._reconcile_market_history(frame(), incoming)

    def test_duplicate_and_nonmonotonic_incoming_keys_are_rejected(self):
        duplicate = frame(market_row("2026-11-05"), market_row("2026-11-05"))
        with self.assertRaisesRegex(ValueError, "duplicate instrument/date keys"):
            WarehouseLoader._reconcile_market_history(frame(), duplicate)

        out_of_order = frame(market_row("2026-11-06"), market_row("2026-11-05"))
        with self.assertRaisesRegex(ValueError, "nonmonotonic"):
            WarehouseLoader._reconcile_market_history(frame(), out_of_order)

    def test_invalid_new_ohlc_rejected(self):
        invalid = frame(market_row("2026-11-06"))
        invalid.loc[0, "low"] = 0
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            WarehouseLoader._reconcile_market_history(frame(), invalid)

    def test_failed_conflict_rolls_back_isolated_transaction(self):
        """Exercise fail-before-publish behavior with SQLite, not live PostgreSQL."""
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE market_prices (trade_date TEXT, close REAL)")
        db.execute("INSERT INTO market_prices VALUES ('2026-11-05', 101.0)")
        db.commit()
        try:
            db.execute("BEGIN")
            db.execute("CREATE TABLE stage_market_prices (trade_date TEXT, close REAL)")
            try:
                WarehouseLoader._reconcile_market_history(
                    frame(market_row("2026-11-05", close=101.0)),
                    frame(market_row("2026-11-05", close=104.0)))
            except ValueError:
                db.rollback()
            else:
                self.fail("conflict must prevent publication")
            self.assertEqual(db.execute("SELECT * FROM market_prices").fetchall(),
                             [("2026-11-05", 101.0)])
            self.assertIsNone(db.execute(
                "SELECT name FROM sqlite_master WHERE name='stage_market_prices'").fetchone())
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
