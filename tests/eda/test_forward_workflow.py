from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant.eda.forward_warehouse import XAU_COLUMNS, XauSnapshot, digest_xau_rows
from quant.eda.forward_workflow import (
    DEFAULT_PROTOCOL, ForwardWorkflowError, audit, ewma_state, forecast_once,
    mature_once, model_code_fingerprint, synthetic_lifecycle_demo,
    verify_run_manifest, write_run_artifacts,
)
from quant.eda.forecast_ledger import SQLiteForecastLedger
from sqlalchemy.exc import OperationalError


def _rows(n: int, *, start: str = "2026-01-01", ingested_at: str = "2026-03-01T10:00:00Z") -> pd.DataFrame:
    dates = pd.date_range(start, periods=n, freq="D")
    returns = np.linspace(-0.006, 0.008, 100)[:n]
    close = 2600 * np.exp(np.cumsum(returns))
    return pd.DataFrame({
        "trade_date": dates, "symbol": "XAUUSD", "open": close * .999,
        "high": close * 1.002, "low": close * .997, "close": close,
        "ohlc_valid": True, "source": "tradingview", "provider_symbol": "OANDA:XAUUSD",
        "source_interval": "1d", "source_timestamp_th": dates.strftime("%Y-%m-%dT07:00:00+07:00"),
        "ingested_at": ingested_at,
    }).loc[:, XAU_COLUMNS]


def _snapshot(rows: pd.DataFrame, read_at: str = "2026-03-01T11:00:00Z") -> XauSnapshot:
    origin = pd.Timestamp(rows.trade_date.iloc[-1]).strftime("%Y-%m-%d")
    return XauSnapshot(rows=rows.copy(), metadata={
        "source": "postgresql", "table": "market_prices", "symbol": "XAUUSD",
        "origin_trade_date": origin, "max_seen_trade_date": origin,
        "row_count": len(rows), "input_rows_sha256": digest_xau_rows(rows),
        "warehouse_watermark": {"max_trade_date": origin,
                                 "max_row_sha256": digest_xau_rows(rows.iloc[[-1]])},
        "source_identity_status": "OBSERVED_UNVERIFIED", "pit_status": "UNVERIFIED",
        "read_finished_at_utc": read_at,
    })


class SequenceReader:
    def __init__(self, *snapshots: XauSnapshot):
        self.snapshots = list(snapshots)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        index = min(self.calls - 1, len(self.snapshots) - 1)
        return self.snapshots[index]


class ForwardWorkflowTests(unittest.TestCase):
    def test_ewma_matches_frozen_pandas_recursion(self):
        close = np.array([100., 101., 99., 103., 102.])
        state, squared = ewma_state(close)
        returns = np.diff(np.log(close))
        expected = pd.Series(returns ** 2).ewm(alpha=.06, adjust=False, min_periods=1).mean().iloc[-1]
        self.assertAlmostEqual(state, expected, places=16)
        np.testing.assert_allclose(squared, returns ** 2)

    def test_forecast_commits_pending_without_post_origin_query_and_retries_idempotently(self):
        rows = _rows(35)
        reader = SequenceReader(_snapshot(rows))
        clock = lambda: datetime.fromisoformat("2026-03-01T12:00:00+00:00")
        with tempfile.TemporaryDirectory() as temp:
            ledger_path = Path(temp) / "ledger.sqlite"
            first = forecast_once(protocol_path=DEFAULT_PROTOCOL, ledger_path=ledger_path,
                                  reader=reader, now=clock)
            second = forecast_once(protocol_path=DEFAULT_PROTOCOL, ledger_path=ledger_path,
                                   reader=reader, now=lambda: datetime.fromisoformat("2026-03-01T12:05:00+00:00"))
            self.assertEqual(first["status"], "FORECASTS_COMMITTED")
            self.assertFalse(first["target_query_performed"])
            self.assertEqual(second["status"], "IDEMPOTENT_REPLAY")
            self.assertEqual(reader.calls, 2)
            ledger = SQLiteForecastLedger(ledger_path)
            self.assertEqual(ledger.status()["forecast_count"], 3)
            self.assertEqual(ledger.status()["by_latest_status"]["PENDING"], 3)
            self.assertEqual(ledger.verify()["status"], "OK")

    def test_model_code_hash_binds_phase15_reference_and_runtime_workflow(self):
        protocol = json.loads(DEFAULT_PROTOCOL.read_text())
        digest, components = model_code_fingerprint(protocol)
        self.assertEqual(components["phase15_3_reference_sha256"],
                         protocol["source_code_sha256"]["src/quant/eda/phase15_3_fair_cutoff.py"])
        runtime = hashlib.sha256(Path("src/quant/eda/forward_workflow.py").read_bytes()).hexdigest()
        self.assertEqual(components["phase21_forward_workflow_sha256"], runtime)
        expected = hashlib.sha256(json.dumps(components, sort_keys=True, separators=(",", ":"),
                                             allow_nan=False).encode()).hexdigest()
        self.assertEqual(digest, expected)

    def test_same_origin_changed_source_snapshot_rejects_reforecast(self):
        initial = _rows(35)
        revised = initial.copy()
        revised.loc[10, "close"] *= .999
        reader = SequenceReader(_snapshot(initial), _snapshot(revised, "2026-03-01T11:30:00Z"))
        with tempfile.TemporaryDirectory() as temp:
            ledger_path = Path(temp) / "ledger.sqlite"
            forecast_once(ledger_path=ledger_path, reader=reader,
                          now=lambda: datetime.fromisoformat("2026-03-01T12:00:00+00:00"))
            with self.assertRaisesRegex(ForwardWorkflowError, "different source snapshot"):
                forecast_once(ledger_path=ledger_path, reader=reader,
                              now=lambda: datetime.fromisoformat("2026-03-01T12:05:00+00:00"))
            self.assertEqual(SQLiteForecastLedger(ledger_path).status()["forecast_count"], 3)

    def test_maturity_scores_only_after_commit_and_is_one_time(self):
        initial = _rows(35)
        later = _rows(55, ingested_at="2026-03-02T13:00:00Z")
        reader = SequenceReader(_snapshot(initial), _snapshot(later, "2026-03-02T14:00:00Z"))
        commit = datetime.fromisoformat("2026-03-01T12:00:00+00:00")
        with tempfile.TemporaryDirectory() as temp:
            ledger_path = Path(temp) / "ledger.sqlite"
            forecast_once(ledger_path=ledger_path, reader=reader, now=lambda: commit)
            scored = mature_once(ledger_path=ledger_path, reader=reader,
                                 now=lambda: datetime.fromisoformat("2026-03-02T15:00:00+00:00"))
            self.assertEqual([row["status"] for row in scored["outcomes"]], ["SCORED"] * 3)
            self.assertEqual([row["horizon"] for row in scored["outcomes"]], [1, 5, 20])
            statuses = SQLiteForecastLedger(ledger_path).status()["by_latest_status"]
            self.assertEqual(statuses["SCORED"], 3)
            repeat = mature_once(ledger_path=ledger_path, reader=reader)
            self.assertEqual(repeat["status"], "NO_PENDING_FORECASTS")

    def test_input_revision_invalidates_without_recomputing_forecast(self):
        initial = _rows(35)
        changed = _rows(55, ingested_at="2026-03-02T13:00:00Z")
        changed.loc[2, "close"] *= 1.01
        reader = SequenceReader(_snapshot(initial), _snapshot(changed, "2026-03-02T14:00:00Z"))
        with tempfile.TemporaryDirectory() as temp:
            ledger_path = Path(temp) / "ledger.sqlite"
            forecast_once(ledger_path=ledger_path, reader=reader,
                          now=lambda: datetime.fromisoformat("2026-03-01T12:00:00+00:00"))
            result = mature_once(ledger_path=ledger_path, reader=reader,
                                 now=lambda: datetime.fromisoformat("2026-03-02T15:00:00+00:00"))
            self.assertTrue(all(row["status"] == "INVALIDATED" for row in result["outcomes"]))

    def test_ingestion_at_or_before_forecast_commit_keeps_target_pending(self):
        initial = _rows(35)
        later = _rows(55, ingested_at="2026-03-01T11:59:00Z")
        reader = SequenceReader(_snapshot(initial), _snapshot(later, "2026-03-02T14:00:00Z"))
        with tempfile.TemporaryDirectory() as temp:
            ledger_path = Path(temp) / "ledger.sqlite"
            forecast_once(ledger_path=ledger_path, reader=reader,
                          now=lambda: datetime.fromisoformat("2026-03-01T12:00:00+00:00"))
            result = mature_once(ledger_path=ledger_path, reader=reader,
                                 now=lambda: datetime.fromisoformat("2026-03-02T15:00:00+00:00"))
            self.assertTrue(all(row["status"] == "INVALIDATED" for row in result["outcomes"]))
            self.assertTrue(all(row["reason"] == "TARGET_PREEXISTED_AT_COMMIT" for row in result["outcomes"]))
            self.assertEqual(SQLiteForecastLedger(ledger_path).status()["by_latest_status"]["INVALIDATED"], 3)

    def test_stale_ingestion_beyond_each_target_horizon_does_not_invalidate(self):
        initial = _rows(35)
        later = _rows(56, ingested_at="2026-03-02T13:00:00Z")
        later.loc[55, "ingested_at"] = "2026-03-01T11:59:00Z"
        reader = SequenceReader(_snapshot(initial), _snapshot(later, "2026-03-02T14:00:00Z"))
        with tempfile.TemporaryDirectory() as temp:
            ledger_path = Path(temp) / "ledger.sqlite"
            forecast_once(ledger_path=ledger_path, reader=reader,
                          now=lambda: datetime.fromisoformat("2026-03-01T12:00:00+00:00"))
            result = mature_once(ledger_path=ledger_path, reader=reader,
                                 now=lambda: datetime.fromisoformat("2026-03-02T15:00:00+00:00"))
            self.assertTrue(all(row["status"] == "SCORED" for row in result["outcomes"]))
            self.assertEqual(SQLiteForecastLedger(ledger_path).status()["by_latest_status"]["SCORED"], 3)

    def test_synthetic_lifecycle_is_separate_and_full_cycle(self):
        with tempfile.TemporaryDirectory() as temp:
            result = synthetic_lifecycle_demo(ledger_path=Path(temp) / "synthetic.sqlite",
                                              now=datetime.fromisoformat("2026-03-01T12:00:00+00:00"))
            self.assertEqual(result["classification"], "SYNTHETIC_TEST")
            self.assertFalse(result["postgresql_accessed"])
            self.assertFalse(result["synthetic_rows_or_returns_persisted"])
            self.assertEqual(result["ledger"]["by_classification"]["SYNTHETIC_TEST"], 3)
            self.assertEqual(result["ledger"]["by_latest_status"]["SCORED"], 3)
            self.assertEqual(result["ledger_audit"]["status"], "OK")

    def test_synthetic_demo_refuses_existing_ledger_path(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "not_empty.sqlite"
            path.write_bytes(b"existing database marker")
            with self.assertRaisesRegex(ForwardWorkflowError, "existing ledger path"):
                synthetic_lifecycle_demo(ledger_path=path)

    def test_cli_writes_failure_run_manifest_for_database_operational_error(self):
        from quant.eda import forward_cli
        with tempfile.TemporaryDirectory() as temp:
            output = io.StringIO()
            with patch.object(forward_cli, "forecast_once",
                              side_effect=OperationalError("SELECT", {}, RuntimeError("db unavailable"))), \
                    redirect_stdout(output):
                code = forward_cli.main(["forecast", "--protocol", str(DEFAULT_PROTOCOL),
                                         "--ledger", str(Path(temp) / "empirical.sqlite"),
                                         "--output-root", temp])
            self.assertEqual(code, 2)
            run_dirs = [path for path in Path(temp).iterdir() if path.is_dir()]
            self.assertEqual(len(run_dirs), 1)
            self.assertTrue((run_dirs[0] / "result.json").is_file())
            self.assertTrue((run_dirs[0] / "manifest.json").is_file())
            manifest = json.loads((run_dirs[0] / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "BLOCKED_OPERATIONAL_PRECONDITION")
            self.assertIn("OperationalError", output.getvalue())

    def test_run_artifact_manifest_verifies_protocol_result_and_ledger_head(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "2026-03-01_19-00-00_xauusd_phase21_forward"
            run.mkdir()
            ledger_path = run / "ledger.sqlite"
            synthetic_lifecycle_demo(ledger_path=ledger_path,
                                     now=datetime.fromisoformat("2026-03-01T12:00:00+00:00"))
            result = {"status": "SYNTHETIC_LIFECYCLE_COMPLETE", "classification": "SYNTHETIC_TEST"}
            artifacts = write_run_artifacts("demo", result, output_root=temp,
                                            ledger_path=ledger_path, run_dir=run,
                                            now=datetime.fromisoformat("2026-03-01T12:00:00+00:00"))
            verified = verify_run_manifest(run)
            self.assertEqual(verified["status"], "OK")
            self.assertEqual(verified["artifact_count"], 3)
            self.assertTrue(artifacts["manifest_sha256"])

    def test_protocol_tampering_fails_preflight(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "protocol.json"
            value = json.loads(DEFAULT_PROTOCOL.read_text())
            value["model"]["decay_lambda"] = 0.9
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ForwardWorkflowError, "checksum"):
                forecast_once(protocol_path=path, ledger_path=Path(temp) / "ledger.sqlite",
                              reader=lambda: self.fail("should not read source"))

    def test_frozen_source_code_hash_drift_blocks_before_source_reader(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "protocol.json"
            value = json.loads(DEFAULT_PROTOCOL.read_text())
            key = "src/quant/eda/phase15_3_fair_cutoff.py"
            value["source_code_sha256"][key] = "0" * 64
            body = {name: item for name, item in value.items() if name != "protocol_sha256"}
            value["protocol_sha256"] = hashlib.sha256(
                json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            path.write_text(json.dumps(value, sort_keys=True))
            with self.assertRaisesRegex(ForwardWorkflowError, "source code hash mismatch"):
                forecast_once(protocol_path=path, ledger_path=Path(temp) / "ledger.sqlite",
                              reader=lambda: self.fail("source reader must not run after code drift"))

    def test_audit_distinguishes_ledger_integrity_from_source_recheck(self):
        with tempfile.TemporaryDirectory() as temp:
            result = audit(ledger_path=Path(temp) / "empty.sqlite")
            self.assertEqual(result["stored_input_hash_integrity"], "VERIFIED_VIA_LEDGER_CHAIN")
            self.assertFalse(result["source_rows_rechecked_by_audit"])
            self.assertIn("mature_once", result["source_rows_rechecked_during"])


if __name__ == "__main__":
    unittest.main()
