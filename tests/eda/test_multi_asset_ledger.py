from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import unittest

from quant.eda.multi_asset_ledger import MultiAssetForecastLedger, MultiAssetLedgerError, SCHEMA_VERSION


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def identity(symbol: str = "XAUUSD", **overrides):
    result={"schema_version":"quant.daily-bar-identity.v1","source_namespace":"postgresql:market_prices",
        "provider_label":"tradingview","provider_symbol":f"OANDA:{symbol}",
        "canonical_symbol":symbol,"instrument_type":"spot_metal",
        "venue_or_session_assumption":"ASSUMED_NATIVE_DAILY",
        "bar_interval":"1d","price_basis":"close",
        "calendar_id_or_assumption":"ASSUMED_SOURCE_DATE_LABELS",
        "timestamp_semantics":"DATE_LABEL_NOT_COMPLETION_TIME","timezone":"UNVERIFIED",
        "contract_version":"quant.daily-bar-identity.v1","source_identity_status":"UNVERIFIED",
        "timing_status":"ASSUMED_AFTER_COMPLETE_BAR"}
    result.update(overrides)
    return result


def forecast(symbol: str = "XAUUSD", horizon: int = 1, **overrides):
    record={"identity":identity(symbol),"protocol_version":"p24-v1","protocol_sha256":digest("protocol"),
        "model_id":"ewma_fixed_0.94","model_version":"1","model_code_sha256":digest("code"),
        "model_config_sha256":digest("config"),"model_state_sha256":digest(f"state-{symbol}-{horizon}"),
        "source_snapshot_sha256":digest(f"snapshot-{symbol}"),"input_sha256":digest(f"input-{symbol}"),
        "origin_key":"2026-11-08","horizon":horizon,
        "target_definition":"sum of next h squared native-row log returns",
        "target_units":"cumulative_squared_log_return","forecast_variance":0.0004,
        "source_read_at_utc":"2026-11-08T10:00:00Z","forecast_clock_utc":"2026-11-08T10:00:01Z",
        "classification":"PROSPECTIVE_UNVERIFIED_CLOCK"}
    record.update(overrides)
    return record


def maturity_details(horizon=1, **overrides):
    details={"target_origin_key":"2026-11-08","target_horizon":horizon,"target_row_count":horizon,
        "target_first_observation_key":"2026-11-09","target_last_observation_key":f"2026-11-{8+horizon:02d}",
        "target_available_at_utc":"2026-11-09T10:00:00Z","target_snapshot_sha256":digest("later-snapshot")}
    details.update(overrides)
    return details


class MultiAssetForecastLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"phase24.sqlite"
        self.ledger=MultiAssetForecastLedger(self.path,
            legacy_linkage={"phase21_file_sha256":digest("p21-file"),"phase21_chain_head_sha256":digest("p21-head")},
            utcnow=lambda:datetime(2026,11,8,10,0,0,tzinfo=timezone.utc))

    def test_atomic_batch_retries_by_complete_identity_and_initializes_pending(self):
        batch=[forecast("XAUUSD",h) for h in (1,5,20)]
        committed=self.ledger.append_forecast_batch(batch)
        retry=self.ledger.append_forecast_batch(batch)
        self.assertEqual([x["status"] for x in committed],["COMMITTED"]*3)
        self.assertEqual([x["status"] for x in retry],["IDEMPOTENT_REPLAY"]*3)
        self.assertEqual(self.ledger.verify()["record_count"],6)
        self.assertEqual(self.ledger.verify()["latest_status_counts"]["PENDING"],3)
        self.assertEqual(len(self.ledger.list_forecasts()),3)

    def test_batch_rollback_does_not_leave_forecast_or_pending_event(self):
        with self.assertRaisesRegex(MultiAssetLedgerError,"strictly positive"):
            self.ledger.append_forecast_batch([forecast(horizon=1),forecast(horizon=5,forecast_variance=0)])
        self.assertEqual(self.ledger.verify()["record_count"],0)
        self.assertEqual(self.ledger.status()["forecast_count"],0)

    def test_idempotency_covers_asset_provider_interval_origin_and_model(self):
        base=forecast()
        self.ledger.append_forecast_batch([base])
        for changed in (
            forecast("XAGUSD"),
            forecast(identity=identity("XAUUSD",provider_symbol="OTHER:XAUUSD")),
            forecast(identity=identity("XAUUSD",bar_interval="1h")),
            forecast(origin_key="2026-11-09",source_read_at_utc="2026-11-09T10:00:00Z",forecast_clock_utc="2026-11-09T10:00:01Z"),
            forecast(model_version="2"),
        ):
            self.assertEqual(self.ledger.append_forecast_batch([changed])[0]["status"],"COMMITTED")
        self.assertEqual(self.ledger.verify()["forecast_count"],6)

    def test_revised_source_snapshot_cannot_create_second_same_origin_forecast(self):
        self.ledger.append_forecast_batch([forecast()])
        with self.assertRaisesRegex(MultiAssetLedgerError,"conflicting immutable payload"):
            self.ledger.append_forecast_batch([forecast(source_snapshot_sha256=digest("different"))])
        self.assertEqual(self.ledger.verify()["forecast_count"],1)

    def test_same_forecast_identity_with_different_value_fails_closed(self):
        self.ledger.append_forecast_batch([forecast()])
        with self.assertRaisesRegex(MultiAssetLedgerError,"conflicting immutable payload"):
            self.ledger.append_forecast_batch([forecast(forecast_variance=0.0005)])

    def test_chronology_and_clock_classification_are_validated(self):
        with self.assertRaisesRegex(MultiAssetLedgerError,"strictly before"):
            self.ledger.append_forecast_batch([forecast(classification="DELAYED_ORIGIN")])
        with self.assertRaisesRegex(MultiAssetLedgerError,"trusted external clock-evidence verifier"):
            self.ledger.append_forecast_batch([forecast(classification="ON_TIME_PROSPECTIVE")])
        with self.assertRaisesRegex(MultiAssetLedgerError,"precedes source"):
            self.ledger.append_forecast_batch([forecast(forecast_clock_utc="2026-11-08T09:59:00Z")])
        delayed=forecast(origin_key="2026-11-07",classification="DELAYED_ORIGIN")
        self.assertEqual(self.ledger.append_forecast_batch([delayed])[0]["status"],"COMMITTED")
        with self.assertRaisesRegex(MultiAssetLedgerError,"must remain DELAYED_ORIGIN"):
            self.ledger.append_forecast_batch([forecast(origin_key="2026-11-07")])

    def test_invalid_identity_or_hash_is_rejected(self):
        with self.assertRaisesRegex(MultiAssetLedgerError,"identity missing"):
            self.ledger.append_forecast_batch([forecast(identity={"canonical_symbol":"XAUUSD"})])
        with self.assertRaisesRegex(MultiAssetLedgerError,"lowercase SHA"):
            self.ledger.append_forecast_batch([forecast(input_sha256="not-a-hash")])

    def test_atomic_initial_pending_then_mature_score_is_exactly_once(self):
        forecast_id=self.ledger.append_forecast_batch([forecast()])[0]["forecast_id"]
        target=digest("target")
        matured=self.ledger.append_event(forecast_id,"MATURED",occurred_at_utc="2026-11-09T10:00:00Z",
            reason_code="H_BARS_OBSERVED",target_sha256=target,target_variance=0.0003,details=maturity_details())
        self.assertEqual(matured["status"],"APPENDED")
        score=math.log(0.0004)+0.0003/0.0004
        result=self.ledger.append_event(forecast_id,"SCORED",occurred_at_utc="2026-11-09T10:00:01Z",
            reason_code="FROZEN_QLIKE",target_sha256=target,target_variance=0.0003,qlike=score,details=maturity_details())
        replay=self.ledger.append_event(forecast_id,"SCORED",occurred_at_utc="2026-11-09T10:00:01Z",
            reason_code="FROZEN_QLIKE",target_sha256=target,target_variance=0.0003,qlike=score,details=maturity_details())
        self.assertEqual(result["status"],"APPENDED")
        self.assertEqual(replay["status"],"IDEMPOTENT_REPLAY")
        with self.assertRaisesRegex(MultiAssetLedgerError,"invalid lifecycle transition"):
            self.ledger.append_event(forecast_id,"SCORED",occurred_at_utc="2026-11-09T10:01:00Z",
                reason_code="SECOND_SCORE",target_sha256=target,target_variance=0.0003,qlike=score,details=maturity_details())
        self.assertEqual(self.ledger.verify()["latest_status_counts"]["SCORED"],1)

    def test_score_must_use_immutable_matured_target_and_exact_qlike(self):
        forecast_id=self.ledger.append_forecast_batch([forecast()])[0]["forecast_id"]
        self.ledger.append_event(forecast_id,"MATURED",occurred_at_utc="2026-11-09T10:00:00Z",
            target_sha256=digest("target"),target_variance=0.0003,details=maturity_details())
        with self.assertRaisesRegex(MultiAssetLedgerError,"does not match"):
            self.ledger.append_event(forecast_id,"SCORED",occurred_at_utc="2026-11-09T10:00:01Z",
                target_sha256=digest("other"),target_variance=0.0003,qlike=0.0,details=maturity_details())

    def test_maturity_rejects_early_incomplete_or_wrong_horizon_targets(self):
        forecast_id=self.ledger.append_forecast_batch([forecast(horizon=5)])[0]["forecast_id"]
        with self.assertRaisesRegex(MultiAssetLedgerError,"strictly later"):
            self.ledger.append_event(forecast_id,"MATURED",occurred_at_utc="2026-11-09T10:00:02Z",
                target_sha256=digest("target"),target_variance=0.001,
                details=maturity_details(5,target_first_observation_key="2026-11-08"))
        with self.assertRaisesRegex(MultiAssetLedgerError,"available at or before"):
            self.ledger.append_event(forecast_id,"MATURED",occurred_at_utc="2026-11-08T10:00:02Z",
                target_sha256=digest("target"),target_variance=0.001,
                details=maturity_details(5,target_available_at_utc="2026-11-08T10:00:00Z"))
        with self.assertRaisesRegex(MultiAssetLedgerError,"exactly h"):
            self.ledger.append_event(forecast_id,"MATURED",occurred_at_utc="2026-11-09T10:00:02Z",
                target_sha256=digest("target"),target_variance=0.001,
                details=maturity_details(5,target_row_count=4))
        with self.assertRaisesRegex(MultiAssetLedgerError,"horizon differs"):
            self.ledger.append_event(forecast_id,"MATURED",occurred_at_utc="2026-11-09T10:00:02Z",
                target_sha256=digest("target"),target_variance=0.001,details=maturity_details(1))

    def test_read_only_status_and_verification_do_not_change_database_bytes(self):
        self.ledger.append_forecast_batch([forecast()])
        before={p.name:p.read_bytes() for p in self.path.parent.iterdir() if p.is_file()}
        readonly=MultiAssetForecastLedger.open_read_only(self.path)
        readonly.status(); readonly.verify(); readonly.metadata(); readonly.integrity_check()
        after={p.name:p.read_bytes() for p in self.path.parent.iterdir() if p.is_file()}
        self.assertEqual(after,before)
        with self.assertRaisesRegex(MultiAssetLedgerError,"opened read-only"):
            readonly.append_forecast_batch([forecast("XAGUSD")])

    def test_absent_read_only_ledger_reports_empty_without_creating_any_files(self):
        missing=self.path.parent/"not-created.sqlite"
        readonly=MultiAssetForecastLedger.open_read_only(missing)
        result=readonly.status()
        self.assertEqual(result["forecast_count"],0)
        self.assertEqual(result["chain"]["status"],"EMPTY_NOT_INITIALIZED")
        self.assertFalse(missing.exists())
        self.assertEqual(readonly.list_forecasts(),[])

    def test_immutable_sql_triggers_and_hash_chain_detect_tampering(self):
        result=self.ledger.append_forecast_batch([forecast()])[0]
        with closing(sqlite3.connect(self.path)) as db, db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE forecasts SET payload_json='{}' WHERE forecast_id=?",(result["forecast_id"],))
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("DELETE FROM evaluation_events")
            db.execute("DROP TRIGGER no_update_ledger_records")
            row=db.execute("SELECT sequence,payload_json FROM ledger_records WHERE record_type='FORECAST'").fetchone()
            db.execute("UPDATE ledger_records SET payload_json=? WHERE sequence=?",('{"tampered":true}',row[0]))
        verification=self.ledger.verify()
        self.assertFalse(verification["hash_chain_valid"])
        self.assertFalse(verification["record_references_valid"])
        self.assertFalse(verification["valid"])

    def test_linkage_metadata_and_forecast_records_live_only_in_new_database(self):
        metadata=self.ledger.metadata()
        self.assertEqual(metadata["schema_version"],SCHEMA_VERSION)
        self.assertEqual(metadata["legacy_linkage"]["phase21_chain_head_sha256"],digest("p21-head"))
        self.assertFalse(self.ledger.verify()["legacy_database_accessed"])


if __name__=="__main__":
    unittest.main()
