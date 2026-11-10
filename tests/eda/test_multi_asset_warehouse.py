from __future__ import annotations

import unittest
from unittest.mock import MagicMock,patch

import pandas as pd

from quant.eda.multi_asset_identity import (
    KNOWN_MARKET_SYMBOLS, REQUEST_ECHO_PREFIX, UNVERIFIED_PROVIDER_SYMBOL,
    identity_from_observed_labels,
)
from quant.eda.multi_asset_warehouse import MultiAssetWarehouseError, SYMBOLS, read_multi_asset_snapshot, validate_snapshot


def _rows():
    rows=[]
    for symbol in SYMBOLS:
        spec=KNOWN_MARKET_SYMBOLS[symbol]
        provider="not_supplied" if spec["provider_symbol"]==UNVERIFIED_PROVIDER_SYMBOL else spec["provider_symbol"]
        interval="not_supplied" if spec["interval"]=="UNVERIFIED_INTERVAL" else spec["interval"]
        for i,date in enumerate(pd.date_range("2026-11-01",periods=22,freq="D")):
            close=100.0+i*.1
            rows.append({"trade_date":date,"symbol":symbol,"open":close*.999,"high":close*1.01,
                "low":close*.99,"close":close,"ohlc_valid":True,"source":spec["source"],
                "provider_symbol":provider,"source_interval":interval,
                "source_timestamp_th":None,"ingested_at":"2026-11-08T12:00:00+00:00"})
    return pd.DataFrame(rows)


class MultiAssetWarehouseTests(unittest.TestCase):
    def test_postgres_reader_uses_verified_repeatable_read_only_snapshot_and_symbol_scope(self):
        engine=MagicMock(); conn=MagicMock(); tx=MagicMock()
        engine.connect.return_value.__enter__.return_value=conn; conn.begin.return_value=tx
        class Mappings:
            def __init__(self,row): self.row=row
            def one(self): return self.row
        before={"database_name":"warehouse","isolation":"repeatable read","read_only":"on","snapshot_id":"7:7:","started_at":"2026-11-08T12:00:00Z"}
        after={"isolation":"repeatable read","read_only":"on","snapshot_id":"7:7:"}
        responses=[MagicMock(mappings=MagicMock(return_value=Mappings(before))),
                   MagicMock(mappings=MagicMock(return_value=Mappings(after)))]
        conn.execute.side_effect=[MagicMock(),*responses]
        subset=_rows().loc[lambda x:x.symbol.eq("XAUUSD")].copy()
        with patch("quant.eda.multi_asset_warehouse.pd.read_sql",return_value=subset) as read:
            result=read_multi_asset_snapshot(engine=engine,symbols=("XAUUSD",))
        first=conn.execute.call_args_list[0].args[0].text
        self.assertIn("REPEATABLE READ, READ ONLY",first)
        self.assertTrue(tx.commit.called)
        self.assertEqual(result.metadata["database_snapshot_id"],"7:7:")
        self.assertTrue(result.metadata["read_only_verified"])
        self.assertTrue(result.metadata["snapshot_stable"])
        self.assertEqual(result.metadata["requested_symbols"],["XAUUSD"])
        self.assertEqual(set(result.rows_by_symbol),{"XAUUSD"})
        self.assertEqual(read.call_args.kwargs["params"],{"symbols":["XAUUSD"]})

    def test_snapshot_preserves_unknown_provider_metadata_and_quarantines_known_silver_event(self):
        result=validate_snapshot(_rows(),snapshot_id="1:1:",
            read_started_at_utc="2026-11-08T12:00:00+00:00",read_finished_at_utc="2026-11-08T12:00:01+00:00")
        self.assertEqual(len(result.contracts),5)
        self.assertEqual(result.contracts["^GSPC"].identity.provider_symbol,UNVERIFIED_PROVIDER_SYMBOL)
        self.assertEqual(result.contracts["^GSPC"].observed_provider_symbol,"not_supplied")
        self.assertEqual(result.quality_by_symbol["XAGUSD"]["status"],"QUARANTINED_ANOMALY")
        self.assertEqual(result.quality_by_symbol["XAUUSD"]["status"],"ELIGIBLE_EXPLORATORY")
        self.assertFalse(result.metadata["raw_rows_persisted"])

    def test_mixed_legacy_and_request_echo_rows_keep_unverified_identity_hash(self):
        rows = _rows()
        mask = rows["symbol"].eq("^GSPC")
        rows.loc[mask & rows["trade_date"].ge(pd.Timestamp("2026-11-12")),
                 "provider_symbol"] = f"{REQUEST_ECHO_PREFIX}^GSPC"
        rows.loc[mask & rows["trade_date"].ge(pd.Timestamp("2026-11-12")),
                 "source_interval"] = f"{REQUEST_ECHO_PREFIX}1d"
        original = identity_from_observed_labels(canonical_symbol="^GSPC", source="yfinance",
            provider_symbol="not_supplied", source_interval="not_supplied")

        result = validate_snapshot(rows, snapshot_id="1:2:",
            read_started_at_utc="2026-11-08T12:00:00+00:00",
            read_finished_at_utc="2026-11-08T12:00:01+00:00")
        contract = result.contracts["^GSPC"]
        self.assertEqual(contract.requested_symbol, "^GSPC")
        self.assertEqual(contract.requested_interval, "1d")
        self.assertEqual(contract.identity.provider_symbol, UNVERIFIED_PROVIDER_SYMBOL)
        self.assertEqual(contract.identity.bar_interval, "UNVERIFIED_INTERVAL")
        self.assertEqual(contract.identity.identity_hash, original.identity.identity_hash)
        self.assertEqual(contract.to_dict()["status"], "OBSERVED_UNVERIFIED")

    def test_conflicting_request_echoes_fail_closed(self):
        for field, bad_value in (("provider_symbol", f"{REQUEST_ECHO_PREFIX}^VIX"),
                                 ("source_interval", f"{REQUEST_ECHO_PREFIX}1h")):
            with self.subTest(field=field):
                rows = _rows()
                mask = rows["symbol"].eq("^GSPC")
                echo_rows = mask & rows["trade_date"].ge(pd.Timestamp("2026-11-12"))
                rows.loc[echo_rows, field] = (
                    f"{REQUEST_ECHO_PREFIX}^GSPC" if field == "provider_symbol"
                    else f"{REQUEST_ECHO_PREFIX}1d")
                rows.loc[mask & rows["trade_date"].eq(pd.Timestamp("2026-11-15")), field] = bad_value
                with self.assertRaisesRegex(MultiAssetWarehouseError, "conflicting"):
                    validate_snapshot(rows, snapshot_id="1:3:",
                        read_started_at_utc="2026-11-08T12:00:00+00:00",
                        read_finished_at_utc="2026-11-08T12:00:01+00:00")

    def test_mixed_or_invalid_source_rows_fail_closed(self):
        rows=_rows(); rows.loc[0,"close"]=-1
        with self.assertRaisesRegex(Exception,"positive"):
            validate_snapshot(rows,snapshot_id="1:1:",read_started_at_utc="x",read_finished_at_utc="y")
        rows=_rows(); rows.loc[0,"provider_symbol"]="wrong"
        with self.assertRaises(MultiAssetWarehouseError):
            validate_snapshot(rows,snapshot_id="1:1:",read_started_at_utc="x",read_finished_at_utc="y")


if __name__=="__main__":
    unittest.main()
