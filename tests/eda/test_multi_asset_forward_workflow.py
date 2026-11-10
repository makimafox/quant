from __future__ import annotations

from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from unittest.mock import patch

from quant.eda.multi_asset_identity import KNOWN_MARKET_SYMBOLS,UNVERIFIED_PROVIDER_SYMBOL
from quant.eda.multi_asset_ledger import MultiAssetForecastLedger
from quant.eda.multi_asset_warehouse import SYMBOLS,validate_snapshot
from quant.eda.multi_asset_forward_workflow import (
    DEFAULT_PROTOCOL,DEFAULT_RUN,PHASE21_LEDGER,MultiAssetForwardError,_ewma_state,_input_hash,
    _ledger,_qlike,_source_hash,build_freshness_status,check,forecast_once,load_protocol,mature_once,status,
)
from quant.eda.forward_workflow import ewma_state as phase21_ewma_state


def _snapshot(date: str, ingested: str):
    rows=[]
    for symbol in SYMBOLS:
        spec=KNOWN_MARKET_SYMBOLS[symbol]
        provider="not_supplied" if spec["provider_symbol"]==UNVERIFIED_PROVIDER_SYMBOL else spec["provider_symbol"]
        interval="not_supplied" if spec["interval"]=="UNVERIFIED_INTERVAL" else spec["interval"]
        for i,day in enumerate(pd.date_range("2026-10-01",periods=35,freq="D")):
            close=100+i*.1
            rows.append({"trade_date":day,"symbol":symbol,"open":close*.999,"high":close*1.01,
                "low":close*.99,"close":close,"ohlc_valid":True,"source":spec["source"],
                "provider_symbol":provider,"source_interval":interval,"source_timestamp_th":None,
                "ingested_at":ingested})
        rows[-1]["trade_date"]=pd.Timestamp(date)
    return validate_snapshot(pd.DataFrame(rows),snapshot_id="fixture:1:",
        read_started_at_utc="2026-11-08T15:00:00+00:00",read_finished_at_utc="2026-11-08T15:00:01+00:00")


def _snapshot_with_targets(*,target_ingested="2026-11-09T15:00:00+00:00",revise_prefix=False):
    source=_snapshot("2026-11-08","2026-11-08T15:00:00+00:00")
    rows=pd.concat([frame.copy() for frame in source.rows_by_symbol.values()],ignore_index=True)
    # Target observations are separate later native rows for each configured feed.
    for symbol in SYMBOLS:
        spec=KNOWN_MARKET_SYMBOLS[symbol]
        provider="not_supplied" if spec["provider_symbol"]==UNVERIFIED_PROVIDER_SYMBOL else spec["provider_symbol"]
        interval="not_supplied" if spec["interval"]=="UNVERIFIED_INTERVAL" else spec["interval"]
        for j,day in enumerate(pd.date_range("2026-11-09",periods=20,freq="D")):
            close=104.0+j*.12
            rows.loc[len(rows)]={"trade_date":day,"symbol":symbol,"open":close*.999,"high":close*1.01,
                "low":close*.99,"close":close,"ohlc_valid":True,"source":spec["source"],
                "provider_symbol":provider,"source_interval":interval,"source_timestamp_th":None,
                "ingested_at":target_ingested}
    if revise_prefix:
        index=rows.index[(rows.symbol=="XAUUSD") & (pd.to_datetime(rows.trade_date).dt.strftime("%Y-%m-%d")=="2026-11-08")][0]
        rows.loc[index,"close"]*=1.001
    return validate_snapshot(rows,snapshot_id="fixture:later:",
        read_started_at_utc="2026-11-29T15:00:00+00:00",read_finished_at_utc="2026-11-29T15:00:01+00:00")


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _seed_synthetic_forecasts(ledger_path: Path) -> None:
    """Seed lifecycle fixtures directly; unknown clocks cannot pass forecast_once."""
    snapshot = _snapshot("2026-11-08", "2026-11-08T15:00:00+00:00")
    protocol = load_protocol(DEFAULT_PROTOCOL)
    ledger = _ledger(ledger_path, writable=True, protocol=protocol)
    records = []
    for symbol, rows in snapshot.rows_by_symbol.items():
        if symbol == "XAGUSD":  # unresolved anomaly stays quarantined
            continue
        for horizon in (1, 5, 20):
            records.append({
                "identity": snapshot.contracts[symbol].identity.to_dict(),
                "protocol_version": protocol["schema_version"],
                "protocol_sha256": protocol["protocol_sha256"],
                "model_id": protocol["model"]["model_id"],
                "model_version": protocol["model"]["model_version"],
                "model_code_sha256": _digest("synthetic-model-code"),
                "model_config_sha256": _digest("synthetic-model-config"),
                "model_state_sha256": _digest(f"synthetic-state:{symbol}:{horizon}"),
                "source_snapshot_sha256": _source_hash(rows),
                "input_sha256": _input_hash(rows),
                "origin_key": snapshot.quality_by_symbol[symbol]["date_end"],
                "horizon": horizon,
                "target_definition": protocol["model"]["target"],
                "target_units": protocol["model"]["target_units"],
                "forecast_variance": 0.001 * horizon,
                "source_read_at_utc": snapshot.metadata["read_finished_at_utc"],
                "forecast_clock_utc": "2026-11-08T16:00:00+00:00",
                "classification": "SYNTHETIC_TEST",
            })
    ledger.append_forecast_batch(records)


class MultiAssetForwardWorkflowTests(unittest.TestCase):
    def test_fixed_ewma_recursion_matches_legacy_reference_and_qlike_formula(self):
        closes=[100.,101.,99.5,102.,103.]
        state,squared=_ewma_state(closes)
        old_state,old_squared=phase21_ewma_state(closes)
        self.assertEqual(squared.tolist(),old_squared.tolist())
        self.assertAlmostEqual(state,old_state,places=15)
        constant_state,_=_ewma_state([10.,10.,10.])
        self.assertEqual(constant_state,0.0)
        self.assertAlmostEqual(_qlike(.004,.002),.004/.002+math.log(.002))

    def test_stale_baseline_rows_block_forecasts_and_do_not_initialize_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger=Path(tmp)/"phase24.sqlite"
            result=forecast_once(commit=True,protocol_path=DEFAULT_PROTOCOL,ledger_path=ledger,
                reader=lambda:_snapshot("2026-11-05","2026-11-07T23:00:00+00:00"),
                now=lambda:datetime(2026,11,8,16,tzinfo=timezone.utc))
            self.assertEqual(result["status"],"BLOCKED_NEW_OBSERVATIONS_OR_CLOCKS")
            self.assertFalse(ledger.exists())
            self.assertFalse(result["target_query_performed"])
            self.assertEqual(result["forecast_count"],0)
            self.assertEqual(result["assets"]["XAGUSD"]["forecast_readiness"],"QUARANTINED_ANOMALY")

    def test_fresh_assumed_clock_dry_run_emits_no_forecast_values_or_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger=Path(tmp)/"phase24.sqlite"
            result=forecast_once(commit=False,protocol_path=DEFAULT_PROTOCOL,ledger_path=ledger,
                reader=lambda:_snapshot("2026-11-08","2026-11-08T15:00:00+00:00"),
                now=lambda:datetime(2026,11,8,16,tzinfo=timezone.utc))
            self.assertEqual(result["status"],"DRY_RUN_READY")
            self.assertEqual(result["prospective_candidate_count"],4)
            self.assertEqual(result["forecast_commit_eligible_count"],0)
            self.assertFalse(result["forecast_values_emitted"])
            self.assertFalse(ledger.exists())
            self.assertNotIn("forecast_variances",str(result))

    def test_explicit_commit_blocks_unknown_completion_clock_and_does_not_create_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path=Path(tmp)/"phase24.sqlite"
            result=forecast_once(commit=True,protocol_path=DEFAULT_PROTOCOL,ledger_path=ledger_path,
                reader=lambda:_snapshot("2026-11-08","2026-11-08T15:00:00+00:00"),
                now=lambda:datetime(2026,11,8,16,tzinfo=timezone.utc))
            self.assertEqual(result["status"],"BLOCKED_NEW_OBSERVATIONS_OR_CLOCKS")
            self.assertEqual(result["forecast_count"],0)
            self.assertEqual(result["commit_blocked_reason"],"SOURCE_BAR_COMPLETION_CLOCK_UNVERIFIED")
            self.assertFalse(ledger_path.exists())
            self.assertFalse(result["target_query_performed"])
            self.assertNotEqual(ledger_path.resolve(),PHASE21_LEDGER.resolve())

    def test_repeated_isolated_fixture_runs_have_identical_core_ledger_hashes(self):
        results=[]
        for _ in range(2):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/"phase24.sqlite"
                result=forecast_once(commit=True,protocol_path=DEFAULT_PROTOCOL,ledger_path=path,
                    reader=lambda:_snapshot("2026-11-08","2026-11-08T15:00:00+00:00"),
                    now=lambda:datetime(2026,11,8,16,tzinfo=timezone.utc))
                results.append(result)
                self.assertFalse(path.exists())
        self.assertEqual(results[0]["status"],results[1]["status"])
        self.assertEqual(results[0]["assets"],results[1]["assets"])

    def test_legacy_phase21_path_is_rejected_for_v2_writes(self):
        with self.assertRaisesRegex(MultiAssetForwardError,"never use.*Phase21"):
            forecast_once(commit=True,protocol_path=DEFAULT_PROTOCOL,ledger_path=PHASE21_LEDGER,
                reader=lambda:(_ for _ in ()).throw(AssertionError("reader must not run")))

    def test_current_label_with_unknown_completion_time_is_not_forecast_eligible(self):
        """A same-day label could still be partial; no completion clock means no commit."""
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "must-not-exist.sqlite"
            result = forecast_once(commit=True, protocol_path=DEFAULT_PROTOCOL, ledger_path=ledger,
                reader=lambda: _snapshot("2026-11-08", "2026-11-08T15:00:00+00:00"),
                now=lambda: datetime(2026, 11, 8, 16, tzinfo=timezone.utc))
            self.assertEqual(result["prospective_candidate_count"], 4)
            self.assertEqual(result["forecast_count"], 0)
            self.assertEqual(result["commit_blocked_reason"],
                             "SOURCE_BAR_COMPLETION_CLOCK_UNVERIFIED")
            self.assertFalse(result["target_query_performed"])
            self.assertFalse(result["forecast_committed"])
            self.assertTrue(all(not item["forecast_commit_eligible"]
                                for item in result["assets"].values()))
            self.assertFalse(ledger.exists())

    def test_sunday_and_us_holiday_never_infer_expected_missing_bars(self):
        snapshot = _snapshot("2026-11-06", "2026-11-07T23:00:00+00:00")
        phase24 = {symbol: {"forecast_readiness": "PENDING_DATA"} for symbol in SYMBOLS}
        clocks = (
            datetime(2026, 11, 8, 14, tzinfo=timezone.utc),   # Sunday
            datetime(2026, 11, 26, 14, tzinfo=timezone.utc),  # US Thanksgiving
            datetime(2026, 3, 8, 7, tzinfo=timezone.utc),    # US spring DST transition
            datetime(2026, 11, 1, 6, tzinfo=timezone.utc),   # US autumn DST transition
        )
        for clock in clocks:
            with self.subTest(clock=clock.date()):
                result = build_freshness_status(snapshot, phase24, clock)
                self.assertEqual(set(result["assets"]), set(SYMBOLS))
                for asset in result["assets"].values():
                    self.assertEqual(asset["calendar_basis"], "UNKNOWN")
                    self.assertIsNone(asset["expected_missing_bars"])
                    self.assertNotEqual(asset["ingestion_status"], "STALE")
                    self.assertIn("SESSION_CALENDAR_UNVERIFIED", asset["reason_codes"])

    def test_check_and_status_leave_isolated_forecast_ledgers_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            phase21_path = root / "phase21_fixture.sqlite"
            phase21_path.write_bytes(b"synthetic phase21 anchor bytes")
            phase24_path = root / "phase24_fixture.sqlite"
            MultiAssetForecastLedger(phase24_path)

            protocol = json.loads(Path(DEFAULT_PROTOCOL).read_text(encoding="utf-8"))
            protocol["phase21_preservation"]["file_sha256"] = hashlib.sha256(
                phase21_path.read_bytes()).hexdigest()
            body = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
            encoded = json.dumps(body, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False, allow_nan=False).encode()
            protocol["protocol_sha256"] = hashlib.sha256(encoded).hexdigest()
            protocol_path = root / "protocol.json"
            protocol_path.write_text(json.dumps(protocol), encoding="utf-8")

            def file_snapshot():
                return {path.name: path.read_bytes() for path in root.glob("*.sqlite*") if path.is_file()}

            before = file_snapshot()
            reader = lambda: _snapshot("2026-11-05", "2026-11-07T23:00:00+00:00")
            clock = lambda: datetime(2026, 11, 8, 16, tzinfo=timezone.utc)
            with patch("quant.eda.multi_asset_forward_workflow.PHASE21_LEDGER", phase21_path):
                checked = check(protocol_path=protocol_path, ledger_path=phase24_path,
                                reader=reader, now=clock)
                reported = status(protocol_path=protocol_path, ledger_path=phase24_path,
                                  reader=reader, now=clock)

            self.assertEqual(checked["status"], "OK")
            self.assertEqual(reported["status"], "OK")
            self.assertFalse(checked["target_labels_read"])
            self.assertFalse(reported["forecast_committed"])
            self.assertEqual(file_snapshot(), before)

    def test_later_native_observations_mature_and_score_once_as_unverified(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path=Path(tmp)/"phase24.sqlite"
            _seed_synthetic_forecasts(ledger_path)
            result=mature_once(commit=True,protocol_path=DEFAULT_PROTOCOL,ledger_path=ledger_path,
                reader=lambda **kwargs:_snapshot_with_targets(),now=lambda:datetime(2026,11,29,16,tzinfo=timezone.utc))
            self.assertEqual(result["status"],"MATURITY_PROCESSED")
            self.assertEqual(result["aggregate_counts"]["SCORED"],12)
            self.assertEqual(len(result["outcomes"]),12)
            self.assertTrue(all(x.get("evaluation_classification")=="FORWARD_EXPLORATORY_UNVERIFIED" for x in result["outcomes"]))
            self.assertFalse(result["target_values_or_QLIKE_emitted"])
            self.assertNotIn("target_variance",str(result))
            self.assertNotIn("forecast_variance",str(result))
            audit=MultiAssetForecastLedger.open_read_only(ledger_path).verify()
            self.assertEqual(audit["latest_status_counts"]["SCORED"],12)

    def test_target_ingested_at_not_after_commit_remains_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path=Path(tmp)/"phase24.sqlite"
            _seed_synthetic_forecasts(ledger_path)
            result=mature_once(commit=False,protocol_path=DEFAULT_PROTOCOL,ledger_path=ledger_path,
                reader=lambda **kwargs:_snapshot_with_targets(target_ingested="2026-11-08T16:00:00+00:00"),
                now=lambda:datetime(2026,11,29,16,tzinfo=timezone.utc))
            self.assertEqual(result["aggregate_counts"]["PENDING_NEW_OBSERVATIONS"],12)
            self.assertEqual(MultiAssetForecastLedger.open_read_only(ledger_path).verify()["latest_status_counts"]["PENDING"],12)

    def test_absent_later_bars_remain_pending_without_targets_or_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path=Path(tmp)/"phase24.sqlite"
            origin_snapshot=_snapshot("2026-11-08","2026-11-08T15:00:00+00:00")
            _seed_synthetic_forecasts(ledger_path)
            result=mature_once(commit=True,protocol_path=DEFAULT_PROTOCOL,ledger_path=ledger_path,
                reader=lambda **kwargs:origin_snapshot,now=lambda:datetime(2026,11,9,16,tzinfo=timezone.utc))
            self.assertEqual(result["status"],"MATURITY_PROCESSED")
            self.assertEqual(result["aggregate_counts"]["PENDING_NEW_OBSERVATIONS"],12)
            self.assertEqual(result["aggregate_counts"]["SCORED"],0)
            self.assertFalse(result["target_values_or_QLIKE_emitted"])
            states=MultiAssetForecastLedger.open_read_only(ledger_path).verify()["latest_status_counts"]
            self.assertEqual(states["PENDING"],12); self.assertEqual(states["SCORED"],0)

    def test_prefix_revision_invalidates_forecast_without_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path=Path(tmp)/"phase24.sqlite"
            _seed_synthetic_forecasts(ledger_path)
            result=mature_once(commit=True,protocol_path=DEFAULT_PROTOCOL,ledger_path=ledger_path,
                reader=lambda **kwargs:_snapshot_with_targets(revise_prefix=True),
                now=lambda:datetime(2026,11,29,16,tzinfo=timezone.utc))
            self.assertEqual(result["aggregate_counts"]["INVALIDATED"],3)
            states=MultiAssetForecastLedger.open_read_only(ledger_path).verify()["latest_status_counts"]
            self.assertEqual(states["INVALIDATED"],3); self.assertEqual(states["SCORED"],9)


if __name__=="__main__":
    unittest.main()
