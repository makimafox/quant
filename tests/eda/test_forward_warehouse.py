from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from quant.eda.forward_warehouse import (
    WarehouseSnapshotError,
    digest_xau_rows,
    _validate_rows,
    metadata_json,
    read_xau_row,
    read_xau_snapshot,
)


def _rows(dates=("2026-11-04", "2026-11-05")):
    return pd.DataFrame({
        "trade_date": dates,
        "symbol": ["XAUUSD"] * len(dates),
        "open": [100.0] * len(dates), "high": [102.0] * len(dates),
        "low": [99.0] * len(dates), "close": [101.0] * len(dates),
        "ohlc_valid": [True] * len(dates),
        "source": ["tradingview"] * len(dates),
        "provider_symbol": ["OANDA:XAUUSD"] * len(dates),
        "source_interval": ["1d"] * len(dates),
        "source_timestamp_th": ["2026-11-04T12:00:00+07:00"] * len(dates),
        "ingested_at": ["2026-11-04T05:00:00+00:00"] * len(dates),
    })


class ForwardWarehouseTests(unittest.TestCase):
    def test_snapshot_validates_and_hashes_without_putting_prices_in_metadata(self):
        rows, metadata = _validate_rows(_rows(), after_date=None)
        self.assertEqual(metadata["origin_trade_date"], "2026-11-05")
        self.assertEqual(metadata["row_count"], 2)
        self.assertEqual(metadata["source_identity_status"], "OBSERVED_UNVERIFIED")
        self.assertEqual(metadata["pit_status"], "UNVERIFIED")
        self.assertEqual(metadata["warehouse_watermark"]["max_trade_date"], "2026-11-05")
        self.assertEqual(len(metadata["input_rows_sha256"]), 64)
        self.assertEqual(metadata["input_rows_sha256"], digest_xau_rows(rows))
        self.assertNotIn("101.0", metadata_json(type("S", (), {"metadata": metadata})()))
        self.assertEqual(len(rows), 2)

    def test_duplicate_or_nonchronological_rows_fail_closed(self):
        with self.assertRaisesRegex(WarehouseSnapshotError, "duplicate or nonchronological"):
            _validate_rows(_rows(("2026-11-05", "2026-11-05")), after_date=None)
        with self.assertRaisesRegex(WarehouseSnapshotError, "duplicate or nonchronological"):
            _validate_rows(_rows(("2026-11-05", "2026-11-04")), after_date=None)

    def test_invalid_ohlc_and_changed_source_identity_fail_closed(self):
        bad = _rows()
        bad.loc[0, "low"] = 103.0
        with self.assertRaisesRegex(WarehouseSnapshotError, "invalid, nonpositive, or incoherent"):
            _validate_rows(bad, after_date=None)
        changed = _rows()
        changed.loc[0, "source_interval"] = "1h"
        with self.assertRaisesRegex(WarehouseSnapshotError, "labels changed"):
            _validate_rows(changed, after_date=None)

    def test_after_date_rows_must_be_strictly_later(self):
        with self.assertRaisesRegex(WarehouseSnapshotError, "at or before"):
            _validate_rows(_rows(), after_date="2026-11-05")

    def test_empty_post_origin_snapshot_is_pending_not_a_data_error(self):
        empty = _rows().iloc[0:0]
        _, metadata = _validate_rows(empty, after_date="2026-11-05")
        self.assertEqual(metadata["row_count"], 0)
        self.assertIsNone(metadata["warehouse_watermark"])

    @patch("quant.eda.forward_warehouse.pd.read_sql")
    def test_read_uses_read_only_repeatable_transaction_and_returns_no_persisted_rows(self, read_sql):
        engine = MagicMock()
        connection = MagicMock()
        transaction = MagicMock()
        engine.connect.return_value.__enter__.return_value = connection
        connection.begin.return_value = transaction
        read_sql.return_value = _rows()

        snapshot = read_xau_snapshot(engine=engine)

        command = connection.execute.call_args.args[0].text
        self.assertIn("REPEATABLE READ, READ ONLY", command)
        self.assertIn("symbol = 'XAUUSD'", read_sql.call_args.args[0].text)
        self.assertIn("ORDER BY trade_date ASC", read_sql.call_args.args[0].text)
        self.assertIsNone(read_sql.call_args.kwargs["params"]["after_date"])
        transaction.commit.assert_called_once()
        transaction.rollback.assert_not_called()
        self.assertTrue(snapshot.metadata["raw_rows_persisted"] is False)
        self.assertEqual(snapshot.rows["trade_date"].iloc[-1].date().isoformat(), "2026-11-05")

    @patch("quant.eda.forward_warehouse.pd.read_sql", side_effect=RuntimeError("db error"))
    def test_query_error_rolls_back(self, _read_sql):
        engine = MagicMock()
        connection = MagicMock()
        transaction = MagicMock()
        engine.connect.return_value.__enter__.return_value = connection
        connection.begin.return_value = transaction
        with self.assertRaisesRegex(RuntimeError, "db error"):
            read_xau_snapshot(engine=engine)
        transaction.rollback.assert_called_once()
        transaction.commit.assert_not_called()

    @patch("quant.eda.forward_warehouse.pd.read_sql")
    def test_single_origin_read_is_exact_date_and_returns_canonical_digest(self, read_sql):
        engine = MagicMock()
        connection = MagicMock()
        transaction = MagicMock()
        engine.connect.return_value.__enter__.return_value = connection
        connection.begin.return_value = transaction
        read_sql.return_value = _rows(("2026-11-05",))

        snapshot = read_xau_row("2026-11-05", engine=engine)

        query = read_sql.call_args.args[0].text
        self.assertIn("trade_date = :trade_date", query)
        self.assertNotIn("trade_date >", query)
        self.assertEqual(read_sql.call_args.kwargs["params"]["trade_date"].isoformat(), "2026-11-05")
        self.assertEqual(snapshot.metadata["input_rows_sha256"], digest_xau_rows(snapshot.rows))
        self.assertEqual(snapshot.metadata["query_scope"], "single committed origin row only")
        transaction.commit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
