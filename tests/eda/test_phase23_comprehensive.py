from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from quant.eda.phase23_comprehensive import (
    Phase23Error, forecast_identity_contract, forecast_identity_key, ledger_contract_dry_run, macro_cot_descriptives,
    outlier_audit, read_snapshot, target_feasibility,
)


def _market():
    dates=pd.date_range("2026-01-01",periods=6,freq="D")
    xag=np.array([100.0,101.0,69.0,70.0,71.0,72.0])
    xau=np.array([2000.0,2001.0,2002.0,2003.0,2004.0,2005.0])
    rows=[]
    for symbol,closes in (("XAGUSD",xag),("XAUUSD",xau)):
        for d,c in zip(dates,closes):
            rows.append({"trade_date":d,"symbol":symbol,"open":c*.999,"high":c*1.01,
                         "low":c*.99,"close":c,"ohlc_valid":True,"source":"fixture",
                         "provider_symbol":symbol,"source_interval":"1d"})
    return pd.DataFrame(rows)


def _identity():
    return {"source":"postgresql","canonical_symbol":"XAUUSD","provider_stream":"provider:XAU",
            "instrument_type":"spot_metal","frequency":"1d","calendar_session":"native_daily",
            "currency_return_convention":"USD/log_close_return","protocol_id":"p23-test",
            "protocol_version":"2.0","protocol_sha256":"a"*64,
            "information_cutoff_utc":"2026-01-01T00:00:00Z","origin_key":"2026-01-01",
            "horizon":1,"target_definition":"future variance","target_units":"squared_log_return",
            "model_id":"ewma","model_version":"v1","model_code_sha256":"b"*64,
            "model_config_sha256":"c"*64,"model_state_sha256":"d"*64,"input_snapshot_sha256":"e"*64}


class Phase23ComprehensiveTests(unittest.TestCase):
    def test_macro_cot_summary_uses_native_adjacent_rows_without_bridging_month_gap(self):
        snapshot={"metadata":{"snapshot_id":"fixture"},
            "macro":pd.DataFrame({"series_id":["CPIAUCSL"]*3,"obs_date":pd.to_datetime(["2020-01-01","2020-02-01","2020-04-01"]),"value":[100.,101.,103.]}),
            "cot":pd.DataFrame({"commodity":["GOLD"]*3,"report_date":pd.to_datetime(["2020-01-01","2020-01-08","2020-01-22"]),"open_interest":[10.,12.,None]})}
        result=macro_cot_descriptives(snapshot)
        cpi=result["macro"][0]
        self.assertEqual(cpi["level_summary"]["n"],3)
        self.assertEqual(cpi["consecutive_native_row_change"]["n"],1)
        self.assertEqual(cpi["adjacent_pairs_skipped"],1)
        cot=result["cot"][0]["fields"][0]
        self.assertEqual(cot["level_summary"]["n"],2)
        self.assertEqual(cot["consecutive_report_row_absolute_difference"]["n"],1)
        self.assertFalse(result["raw_observations_persisted"])

    def test_xag_outlier_uses_finite_returns_not_leading_nan(self):
        result=outlier_audit(_market())
        self.assertEqual(result["event_date"],"2026-01-03")
        self.assertAlmostEqual(result["event_log_return"],np.log(69/101))
        self.assertEqual(result["previous_date"],"2026-01-02")
        self.assertEqual(result["next_date"],"2026-01-04")
        self.assertFalse(result["source_row_changed"])
        self.assertFalse(result["raw_prices_persisted"])

    def test_target_geometry_counts_native_horizons_without_exporting_labels(self):
        result=target_feasibility(_market())
        gold_h1=next(x for x in result if x["asset"]=="XAUUSD" and x["horizon_native_rows"]==1)
        self.assertEqual(gold_h1["available_origins"],5)
        self.assertEqual(gold_h1["direction_positive"],5)
        gold_h5=next(x for x in result if x["asset"]=="XAUUSD" and x["horizon_native_rows"]==5)
        self.assertEqual(gold_h5["available_origins"],1)
        self.assertEqual(gold_h5["maximum_label_overlap"],5)
        self.assertIn("not estimated",gold_h1["effective_sample_size"])

    def test_identity_retries_are_stable_and_asset_or_contract_variants_do_not_collide(self):
        item=_identity()
        base=forecast_identity_key(item)
        self.assertEqual(base,forecast_identity_key(dict(item)))
        for field,value in (("canonical_symbol","XAGUSD"),("provider_stream","provider:other"),
                            ("frequency","1h"),("calendar_session","exchange_close"),
                            ("information_cutoff_utc","2026-01-02T00:00:00Z"),
                            ("horizon",5),("target_units","percent_squared"),
                            ("model_version","v2"),("input_snapshot_sha256","f"*64)):
            changed=dict(item); changed[field]=value
            self.assertNotEqual(base,forecast_identity_key(changed),field)
        contract=forecast_identity_contract()
        proof=contract["synthetic_contract_proof"]
        self.assertTrue(proof["same_identity_retry_stable"])
        self.assertTrue(proof["all_variants_distinct"])
        self.assertTrue(contract["dry_run_uses_synthetic_fixture"])
        with self.assertRaisesRegex(Phase23Error,"missing fields"):
            forecast_identity_key({"source":"postgresql"})

    def test_ledger_audit_opens_read_only_and_checks_hash_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"ledger.sqlite"
            payload=json.dumps({"status":"PENDING"},sort_keys=True,separators=(",",":"))
            rid="f1"; previous="0"*64
            material={"record_type":"EVENT","record_id":rid,"payload_json":payload,"previous_sha256":previous}
            digest=hashlib.sha256(json.dumps(material,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
            with closing(sqlite3.connect(path)) as db, db:
                db.executescript("CREATE TABLE ledger_records(sequence INTEGER,record_type TEXT,record_id TEXT,payload_json TEXT,previous_sha256 TEXT,record_sha256 TEXT); CREATE TABLE forecasts(forecast_id TEXT,payload_json TEXT); CREATE TABLE evaluation_events(forecast_id TEXT,status TEXT,payload_json TEXT,record_sequence INTEGER);")
                db.execute("INSERT INTO ledger_records VALUES(1,'EVENT','f1',?,?,?)",(payload,previous,digest))
                db.execute("INSERT INTO evaluation_events VALUES('f1','PENDING',?,1)",(payload,))
            before=path.read_bytes()
            result=ledger_contract_dry_run(path)
            self.assertTrue(result["hash_chain_valid"])
            self.assertEqual(result["event_status_counts"],{"PENDING":1})
            self.assertFalse(result["ledger_mutated"])
            self.assertEqual(before,path.read_bytes())

    def test_snapshot_sets_read_only_repeatable_transaction_and_rechecks_snapshot(self):
        engine=MagicMock(); conn=MagicMock(); tx=MagicMock()
        engine.connect.return_value.__enter__.return_value=conn
        conn.begin.return_value=tx
        before={"db":"warehouse","isolation":"repeatable read","read_only":"on","snapshot_id":"1:1:","started_at":"2026-01-01T00:00:00Z"}
        after={"isolation":"repeatable read","read_only":"on","snapshot_id":"1:1:"}
        class Mappings:
            def __init__(self,row): self.row=row
            def one(self): return self.row
        results=[MagicMock(mappings=MagicMock(return_value=Mappings(before))),MagicMock(mappings=MagicMock(return_value=Mappings(after)))]
        conn.execute.side_effect=[MagicMock(),*results]
        market=_market(); macro=pd.DataFrame(columns=["series_id","obs_date","value"]); cot=pd.DataFrame(columns=["commodity","report_date"]); feat=pd.DataFrame(columns=["trade_date"])
        def read_sql(query, _conn):
            sql=str(query)
            if "information_schema.tables" in sql: return pd.DataFrame([{"table_name":"market_prices","table_type":"BASE TABLE"}])
            if "information_schema.columns" in sql: return pd.DataFrame([{"table_name":"market_prices","ordinal_position":1,"column_name":"trade_date","data_type":"date","is_nullable":"NO"}])
            if "pg_constraint" in sql: return pd.DataFrame(columns=["table_name","constraint_name","constraint_type","definition"])
            if "pg_views" in sql: return pd.DataFrame(columns=["viewname","definition"])
            if "FROM market_prices" in sql: return market
            if "FROM macro_indicators" in sql: return macro
            if "FROM cot_positioning" in sql: return cot
            if "FROM quant_daily_features" in sql: return feat
            self.fail(sql)
        with patch("quant.eda.phase23_comprehensive.pd.read_sql",side_effect=read_sql):
            result=read_snapshot(engine)
        self.assertEqual(result["metadata"]["snapshot_id"],"1:1:")
        first=conn.execute.call_args_list[0].args[0].text
        self.assertIn("REPEATABLE READ, READ ONLY",first)
        self.assertEqual(conn.execute.call_count,3)
        tx.commit.assert_called_once()


if __name__=="__main__":
    unittest.main()
