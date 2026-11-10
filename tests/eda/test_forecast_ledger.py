"""Synthetic durability and adversarial tests for the forecast ledger."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from contextlib import closing
import math
from pathlib import Path
import sqlite3
import tempfile
import unittest

from quant.eda.forecast_ledger import ForecastLedgerError, SQLiteForecastLedger


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def forecast(horizon: int = 1, **overrides):
    item = {
        "protocol_version": "phase21.1", "protocol_sha256": digest("protocol"),
        "created_at_utc": "2026-11-08T10:00:01Z", "source": "postgresql",
        "instrument": "XAUUSD", "frequency": "1d", "snapshot_id": "snapshot-001",
        "source_watermark": "2026-11-08", "origin": "2026-11-08",
        "observed_read_at_utc": "2026-11-08T10:00:00Z", "eligible_row_count": 100,
        "input_sha256": digest("input"), "model_id": "ewma_lambda_0_94",
        "model_code_sha256": digest("code"), "model_config_sha256": digest("config"),
        "model_state_sha256": digest("state"), "horizon": horizon,
        "target_definition": "sum of next h squared log returns",
        "forecast_variance": 0.0001, "classification": "PROSPECTIVE",
        "prospective_guard": {"snapshot_max_origin": "2026-11-08",
                              "future_target_rows_visible": False,
                              "guard_read_at_utc": "2026-11-08T10:00:00Z"},
    }
    item.update(overrides)
    return item


class SQLiteForecastLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "forecast.sqlite3"
        self.ledger = SQLiteForecastLedger(self.path, utcnow=lambda: datetime(2026, 11, 8, 10, 0, 1, tzinfo=timezone.utc))

    def test_batch_commits_atomically_and_exact_retry_is_idempotent(self):
        records = [forecast(h) for h in (1, 5, 20)]
        first = self.ledger.append_forecast_batch(records)
        retry = self.ledger.append_forecast_batch(records)
        self.assertEqual([row["status"] for row in first], ["COMMITTED"] * 3)
        self.assertEqual([row["status"] for row in retry], ["IDEMPOTENT_REPLAY"] * 3)
        self.assertEqual(self.ledger.verify()["record_count"], 3)
        self.assertEqual(SQLiteForecastLedger(self.path).verify()["forecast_count"], 3)

    def test_batch_failure_rolls_back_prior_records(self):
        valid = forecast(1)
        invalid = forecast(5, forecast_variance=0.0)
        with self.assertRaises(ForecastLedgerError):
            self.ledger.append_forecast_batch([valid, invalid])
        self.assertEqual(self.ledger.status()["forecast_count"], 0)
        self.assertEqual(self.ledger.verify()["record_count"], 0)

    def test_identity_collision_with_changed_forecast_is_rejected(self):
        self.ledger.append_forecast_batch([forecast()])
        changed = forecast(forecast_variance=0.0002)
        with self.assertRaisesRegex(ForecastLedgerError, "different payload"):
            self.ledger.append_forecast_batch([changed])

    def test_prospective_guard_fails_closed_and_synthetic_class_is_separate(self):
        with self.assertRaisesRegex(ForecastLedgerError, "target observations were visible"):
            self.ledger.append_forecast_batch([forecast(prospective_guard={
                "snapshot_max_origin": "2026-11-08", "future_target_rows_visible": True,
                "guard_read_at_utc": "2026-11-08T10:00:00Z"})])
        synthetic = forecast(classification="SYNTHETIC_TEST")
        synthetic.pop("prospective_guard")
        result = self.ledger.append_forecast_batch([synthetic])
        self.assertEqual(result[0]["status"], "COMMITTED")
        self.assertEqual(self.ledger.status()["by_classification"]["SYNTHETIC_TEST"], 1)

    def test_event_state_machine_is_append_only_and_retry_safe(self):
        forecast_id = self.ledger.append_forecast_batch([forecast()])[0]["forecast_id"]
        pending = self.ledger.append_event(forecast_id, "PENDING", occurred_at_utc="2026-11-08T10:00:02Z")
        replay = self.ledger.append_event(forecast_id, "PENDING", occurred_at_utc="2026-11-08T10:00:02Z")
        self.assertEqual(replay["status"], "IDEMPOTENT_REPLAY")
        self.ledger.append_event(forecast_id, "MATURED", occurred_at_utc="2026-11-09T10:00:00Z",
                                 target_sha256=digest("target"), target_variance=0.0003)
        with self.assertRaisesRegex(ForecastLedgerError, "does not match"):
            self.ledger.append_event(forecast_id, "SCORED", occurred_at_utc="2026-11-09T10:00:30Z",
                                     target_sha256=digest("target"), target_variance=0.0003, qlike=-8.1)
        self.ledger.append_event(forecast_id, "SCORED", occurred_at_utc="2026-11-09T10:01:00Z",
                                 target_sha256=digest("target"), target_variance=0.0003,
                                 qlike=math.log(0.0001) + 0.0003 / 0.0001)
        with self.assertRaisesRegex(ForecastLedgerError, "invalid event transition"):
            self.ledger.append_event(forecast_id, "PENDING", occurred_at_utc="2026-11-09T10:02:00Z")
        self.assertEqual(self.ledger.verify()["event_count"], 3)
        self.assertEqual(pending["status"], "APPENDED")

    def test_listing_forecasts_reports_latest_event_after_restart(self):
        result = self.ledger.append_forecast_batch([forecast()])[0]
        self.ledger.append_event(result["forecast_id"], "PENDING", occurred_at_utc="2026-11-08T10:00:02Z")
        reopened = SQLiteForecastLedger(self.path, utcnow=lambda: datetime(2026, 11, 8, 10, 0, 3, tzinfo=timezone.utc))
        records = reopened.list_forecasts(classification="PROSPECTIVE", latest_status="PENDING")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["forecast"]["forecast_id"], result["forecast_id"])
        self.assertEqual(records[0]["latest_event"]["status"], "PENDING")

    def test_naive_clock_is_rejected(self):
        with self.assertRaisesRegex(ForecastLedgerError, "timezone-aware"):
            self.ledger.append_forecast_batch([forecast(observed_read_at_utc="2026-11-08T10:00:00")])

    def test_database_triggers_reject_update_and_delete(self):
        result = self.ledger.append_forecast_batch([forecast()])[0]
        with closing(sqlite3.connect(self.path)) as db, db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE forecasts SET payload_json='{}' WHERE forecast_id=?", (result["forecast_id"],))
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("DELETE FROM forecasts WHERE forecast_id=?", (result["forecast_id"],))

    def test_hash_chain_tampering_is_detected(self):
        self.ledger.append_forecast_batch([forecast()])
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute("SELECT sequence,payload_json FROM ledger_records").fetchone()
            payload = json.loads(row[1])
            payload["forecast_variance"] = 0.5
            # Simulate an actor capable of changing the schema, beyond the
            # normal append-only trigger protection.
            db.execute("DROP TRIGGER no_update_ledger_records")
            db.execute("UPDATE ledger_records SET payload_json=? WHERE sequence=?",
                       (json.dumps(payload, sort_keys=True, separators=(",", ":")), row[0]))
        with self.assertRaisesRegex(ForecastLedgerError, "digest mismatch"):
            self.ledger.verify()


if __name__ == "__main__":
    unittest.main()
