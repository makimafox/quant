"""Isolated software-correctness tests; fixtures are not empirical observations."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from datetime import datetime, timedelta
from urllib.parse import quote
from unittest.mock import patch

from quant.eda.research_resumption import (
    CORE_TASKS,
    _atomic_json,
    _sha,
    _snapshot_content_hash,
    initialize_state,
    process_terminal_run,
    reconcile_airflow_runs,
    publication_receipt_path,
    dispatch_pending_research,
    _redact_raw_dependency_values,
    _refresh_authorization_status,
)
from quant.eda.features.incremental_ledger import append_snapshot_artifact


BASE_TIME = "2026-11-12T15:00:00+00:00"
RUN_ID = "scheduled__2026-11-12T23:00:00+00:00"
END_TIME = "2026-11-12T23:05:00+00:00"
COUNTS = {"DX-Y.NYB": 2514, "^GSPC": 2513, "^VIX": 2515,
          "XAGUSD": 2582, "XAUUSD": 2582}


def _snapshot(*, xau_fingerprint: str = "a" * 32,
              xau_feature_fingerprint: str = "e" * 32) -> dict:
    groups = []
    for symbol, count in COUNTS.items():
        groups.append({
            "source_identity": {"symbol": symbol, "source": "tradingview",
                                "provider_symbol": f"OANDA:{symbol}",
                                "source_exchange": "OANDA", "source_interval": "1d"},
            "source_id_sha256": hashlib.sha256(symbol.encode()).hexdigest(),
            "row_count": count,
            "first_observation_date": "2016-11-06",
            "maximum_observation_date": "2026-11-05",
            "maximum_source_timestamp_label": "2026-11-05T00:00:00",
            "maximum_ingested_at_label": "2026-11-07T23:00:00+00:00",
            "content_fingerprint": xau_fingerprint if symbol == "XAUUSD" else "b" * 32,
            "feature_value_input_fingerprint": (
                xau_feature_fingerprint if symbol == "XAUUSD" else "f" * 32),
        })
    tables = {"market_prices": {"group_count": len(groups), "groups": groups},
              "macro_indicators": {"group_count": 1, "groups": []},
              "cot_positioning": {"group_count": 1, "groups": []},
              "quant_daily_features": {"group_count": 1, "groups": []}}
    return {"schema_version": "1.0.0", "database_name": "quant_warehouse",
            "database_role": "quant_readonly", "transaction_snapshot_id": "100:100:",
            "transaction_started_at_utc": BASE_TIME, "observed_at_utc": BASE_TIME,
            "transaction_isolation": "repeatable read", "transaction_read_only": True,
            "source_value_rows_exported": False,
            "timestamp_semantics": "unverified labels",
            "aggregate_query_sha256": "c" * 64, "implementation_sha256": "d" * 64,
            "total_rows_by_table": {"market_prices": 12706}, "tables": tables,
            "snapshot_content_sha256": _snapshot_content_hash("quant_warehouse", tables)}


def _phase64_ref() -> dict:
    return {"symbols": [{"symbol": symbol, "row_count": count,
                         "latest_trade_date": "2026-11-05"}
                        for symbol, count in COUNTS.items()]}


def _states(**overrides) -> dict[str, str]:
    result = {task: "success" for task in CORE_TASKS}
    result.update(overrides)
    return result


def _write_receipt(root: Path, snapshot: dict, run_id: str = RUN_ID) -> None:
    receipt = {"schema_version": "1.0.0", "dag_id": "quant_data_pipeline",
               "run_id": run_id, "publication_status": "PUBLISHED_AND_READ_BACK",
               "captured_at_utc": END_TIME, "snapshot": snapshot}
    receipt["receipt_sha256"] = _sha(receipt)
    _atomic_json(publication_receipt_path(run_id, root=root), receipt)


class ResearchResumptionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "EDA_MISSION.md").write_text(
            "Software-test fixture only: project owner explicitly confirms that authorization "
            "to use the existing PostgreSQL warehouse observations for academic research.\n"
            "Software-test fixture only: PostgreSQL warehouse only; read-only source access; "
            "no warehouse mutation. not independently verified provider or vendor documentation.\n"
        )
        initialize_state(_snapshot(), root=self.root, initialized_at_utc=BASE_TIME,
                         phase64_reference=_phase64_ref())

    def tearDown(self):
        self.temp.cleanup()

    def test_successful_ingestion_with_new_xau_data_queues_tier1(self):
        after = _snapshot(xau_fingerprint="c" * 32,
                          xau_feature_fingerprint="9" * 32)
        _write_receipt(self.root, after)
        decision = process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME,
                                       root=self.root)
        self.assertEqual(decision["status"], "DATA_CHANGED")
        self.assertEqual(decision["resume_tasks"], ["tier1_snapshot_feature_refresh"])
        self.assertNotIn("H49-XAU-REPORTED-VOLUME-SHOCK", decision["resume_tasks"])

    def test_non_feature_xau_change_does_not_queue_tier1(self):
        after = _snapshot(xau_fingerprint="c" * 32)
        _write_receipt(self.root, after)
        decision = process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME,
                                        root=self.root)
        self.assertEqual(decision["status"], "DATA_CHANGED")
        self.assertTrue(decision["xauusd_source_changed"])
        self.assertFalse(decision["tier1_feature_input_changed"])
        self.assertEqual(decision["resume_tasks"], [])

    def test_successful_dag_without_data_change_does_not_queue_work(self):
        _write_receipt(self.root, _snapshot())
        decision = process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME,
                                       root=self.root)
        self.assertEqual(decision["status"], "NO_DATA_CHANGE")
        self.assertEqual(decision["resume_tasks"], [])
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(state["pending_research_tasks"], [])

    def test_failed_dag_is_recorded_without_snapshot_or_dispatch(self):
        decision = process_terminal_run(RUN_ID, "failed", _states(load_warehouse="failed"),
                                        end_date=END_TIME, root=self.root)
        self.assertEqual(decision["status"], "DAG_FAILED")
        self.assertEqual(decision["resume_tasks"], [])
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(state["last_reconciled_dag_run_id"], RUN_ID)
        self.assertEqual(state["failed_airflow_tasks"][0]["task_id"], "load_warehouse")

    def test_partial_loader_failure_is_recorded_as_failed(self):
        decision = process_terminal_run(RUN_ID, "failed", _states(load_warehouse="failed"),
                                        end_date=END_TIME, root=self.root)
        self.assertEqual(decision["task_states"]["load_warehouse"], "failed")
        self.assertNotIn("snapshot_content_sha256", decision)
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(state["failed_airflow_tasks"][0]["task_id"], "load_warehouse")

    def test_partial_publication_without_readback_is_retryable(self):
        incomplete = _states(verify_publication_snapshot="failed")
        decision = process_terminal_run(RUN_ID, "success", incomplete,
                                        end_date=END_TIME, root=self.root)
        self.assertEqual(decision["status"], "TASK_TERMINAL_STATE_INCOMPLETE")
        self.assertTrue(decision["retryable"])
        state = json.loads((self.root / "state.json").read_text())
        self.assertNotIn(RUN_ID, state["processed_runs"])
        self.assertIn({"run_id": RUN_ID,
                       "task_id": "verify_publication_snapshot",
                       "task_state": "failed",
                       "dag_state": "success"},
                      [{k: item[k] for k in ("run_id", "task_id", "task_state", "dag_state")}
                       for item in state["failed_airflow_tasks"]])
        self.assertEqual(state["resume_decisions"][-1]["status"],
                         "TASK_TERMINAL_STATE_INCOMPLETE")

    def test_missing_authorization_keeps_h49_blocked(self):
        _write_receipt(self.root, _snapshot(xau_fingerprint="d" * 32))
        decision = process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME,
                                       root=self.root)
        self.assertIn("REVIEWED_SOURCE_PROTOCOL_AUTHORIZATION_MISSING",
                      decision["blocked_tasks"]["H49-XAU-REPORTED-VOLUME-SHOCK"])
        self.assertNotIn("H49-XAU-REPORTED-VOLUME-SHOCK", decision["resume_tasks"])

    def test_missing_tier1_authorization_prevents_dispatch(self):
        (self.root / "EDA_MISSION.md").unlink()
        _write_receipt(self.root, _snapshot(xau_fingerprint="8" * 32,
                                            xau_feature_fingerprint="7" * 32))
        decision = process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME,
                                       root=self.root)
        self.assertNotIn("tier1_snapshot_feature_refresh", decision["resume_tasks"])
        self.assertEqual(decision["blocked_tasks"]["tier1_snapshot_feature_refresh"],
                         ["OWNER_ACADEMIC_RESEARCH_AUTHORIZATION_NOT_VERIFIED"])
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(state["pending_research_tasks"][0]["status"], "BLOCKED")
        (self.root / "EDA_MISSION.md").write_text(
            "project owner explicitly confirms that authorization to use the existing "
            "PostgreSQL warehouse observations for academic research.\n"
            "PostgreSQL warehouse only; read-only source access; no warehouse mutation. "
            "not independently verified provider or vendor documentation.\n"
        )
        _refresh_authorization_status(self.root)
        state = json.loads((self.root / "state.json").read_text())
        tier1 = next(item for item in state["pending_research_tasks"]
                     if item["task_id"] == "tier1_snapshot_feature_refresh")
        self.assertEqual(tier1["status"], "PENDING")

    def test_duplicate_events_are_idempotent(self):
        _write_receipt(self.root, _snapshot())
        first = process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME,
                                     root=self.root)
        second = process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME,
                                      root=self.root)
        self.assertEqual(first["status"], second["status"])
        self.assertTrue(second["duplicate_event"])
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(len(state["processed_runs"]), 1)

    def test_process_restart_loads_persisted_state(self):
        _write_receipt(self.root, _snapshot())
        process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME, root=self.root)
        recovered = initialize_state(_snapshot(xau_fingerprint="f" * 32), root=self.root,
                                     phase64_reference={"symbols": []})
        self.assertIn(RUN_ID, recovered["processed_runs"])
        self.assertEqual(recovered["last_processed_dag_run_id"], RUN_ID)

    def test_old_state_migrates_with_eligibility_and_external_dependencies(self):
        path = self.root / "state.json"
        state = json.loads(path.read_text())
        for key in ("last_reconciled_dag_run_id", "pending_external_dependencies",
                    "research_eligibility", "failed_airflow_tasks", "failed_research_tasks"):
            state.pop(key, None)
        state["schema_version"] = "1.0.0"
        state["research_task_dependencies"]["tier1_snapshot_feature_refresh"]["temporal"] = (
            "snapshot-scoped computation only; no historical point-in-time claim")
        state["research_task_dependencies"]["tier1_snapshot_feature_refresh"]["evaluation"] = (
            "descriptive feature generation only; no predictive validation")
        state["research_task_dependencies"]["H49-XAU-REPORTED-VOLUME-SHOCK"]["temporal"] = (
            "BLOCKED; provider availability unverified")
        _atomic_json(path, state)
        recovered = initialize_state(_snapshot(), root=self.root)
        self.assertEqual(recovered["schema_version"], "1.2.0")
        self.assertEqual(recovered["research_eligibility"]["tier1_snapshot_feature_refresh"]["status"],
                         "ELIGIBLE")
        self.assertEqual(recovered["research_task_dependencies"][
            "tier1_snapshot_feature_refresh"]["temporal"]["status"], "SNAPSHOT_SCOPED_ONLY")
        h49 = recovered["research_eligibility"]["H49-XAU-REPORTED-VOLUME-SHOCK"]
        self.assertEqual(h49["status"], "BLOCKED")
        self.assertGreaterEqual(len(recovered["pending_external_dependencies"]), 3)

    def test_baseline_checksum_corruption_fails_closed(self):
        path = self.root / "baseline.json"
        baseline = json.loads(path.read_text())
        baseline["snapshot"]["database_name"] = "tampered"
        path.write_text(json.dumps(baseline))
        with self.assertRaisesRegex(ValueError, "baseline checksum"):
            initialize_state(_snapshot(), root=self.root, phase64_reference=_phase64_ref())

    def test_concurrent_duplicate_events_are_serialized(self):
        after = _snapshot(xau_fingerprint="e" * 32)
        _write_receipt(self.root, after)
        def process():
            return process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME,
                                        root=self.root)
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: process(), range(2)))
        self.assertEqual(sum(result.get("duplicate_event", False) for result in results), 1)
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(len(state["processed_runs"]), 1)

    def test_reconciliation_filters_orders_and_processes_actual_api_candidates(self):
        failed_run = "scheduled__2026-11-11T23:00:00+00:00"
        successful_run = RUN_ID
        api_runs = [
            {"dag_run_id": successful_run, "state": "success",
             "end_date": "2026-11-12T23:05:00Z"},
            {"dag_run_id": "manual__ignored", "state": "success",
             "end_date": "2026-11-12T23:06:00Z"},
            {"dag_run_id": "scheduled__still_running", "state": "running",
             "end_date": None},
            {"dag_run_id": failed_run, "state": "failed",
             "end_date": "2026-11-12T23:04:00Z"},
            {"dag_run_id": "scheduled__before_baseline", "state": "failed",
             "end_date": "2026-11-12T14:59:00Z"},
        ]
        _write_receipt(self.root, _snapshot(), successful_run)
        states = {
            failed_run: _states(load_warehouse="failed"),
            successful_run: _states(),
        }
        def api_get(path, *, token):
            if "/dagRuns?" in path:
                return {"dag_runs": api_runs}
            for run_id in states:
                if f"/dagRuns/{quote(run_id, safe='')}/taskInstances" in path:
                    return {"task_instances": [
                        {"task_id": task_id, "state": state}
                        for task_id, state in states[run_id].items()]}
            raise AssertionError(f"unexpected API path: {path}")
        with patch("quant.eda.research_resumption._airflow_api_token", return_value="token"), \
             patch("quant.eda.research_resumption._airflow_api_get", side_effect=api_get):
            result = reconcile_airflow_runs(root=self.root)
        self.assertEqual(result["terminal_run_count"], 2)
        self.assertEqual([item["run_id"] for item in result["decisions"]],
                         [failed_run, successful_run])
        self.assertEqual([item["status"] for item in result["decisions"]],
                         ["DAG_FAILED", "NO_DATA_CHANGE"])
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(state["last_reconciled_dag_run_id"], successful_run)
        self.assertEqual(state["last_processed_dag_run_id"], successful_run)

    def test_missing_publication_receipt_is_retryable(self):
        decision = process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME,
                                        root=self.root)
        self.assertEqual(decision["status"], "PUBLICATION_UNVERIFIED")
        self.assertTrue(decision["retryable"])
        repeated = process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME,
                                        root=self.root)
        self.assertTrue(repeated["duplicate_event"])
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(state["last_reconciled_dag_run_id"], RUN_ID)
        self.assertNotIn(RUN_ID, state["processed_runs"])
        self.assertIn("RUN_BOUND_PUBLICATION_RECEIPT",
                      {item["dependency"] for item in state["pending_external_dependencies"]})

    def test_restart_safe_dispatch_uses_idempotent_task_key(self):
        _write_receipt(self.root, _snapshot(xau_fingerprint="9" * 32,
                                            xau_feature_fingerprint="8" * 32))
        process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME, root=self.root)
        calls = []
        first = dispatch_pending_research(root=self.root,
                                          feature_runner=lambda: calls.append(1) or {"status": "IDEMPOTENT_REPLAY"})
        second = dispatch_pending_research(root=self.root,
                                           feature_runner=lambda: calls.append(2) or {"status": "APPENDED"})
        self.assertEqual(first["task_count"], 1)
        self.assertEqual(second["task_count"], 0)
        self.assertEqual(calls, [1])

    def test_interrupted_dispatch_recovers_after_lease_and_replays_idempotently(self):
        _write_receipt(self.root, _snapshot(xau_fingerprint="9" * 32,
                                            xau_feature_fingerprint="8" * 32))
        process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME, root=self.root)
        dependencies = []
        for day in range(1, 22):
            value = float(day) + 0.125
            dependencies.append({"symbol": "XAUUSD", "trade_date": f"2026-10-{day:02d}",
                                 "close": value, "close_float_hex": value.hex(),
                                 "source": "tradingview", "provider_symbol": "OANDA:XAUUSD"})
        artifact = _redact_raw_dependency_values({
            "feature_id": "xauusd_snapshot_realized_volatility_20",
            "last_dependency_date": dependencies[-1]["trade_date"],
            "dependency_sha256": _sha(dependencies), "feature_value": 0.01,
            "database_snapshot_id": "fixture-snapshot", "feature_available_at": END_TIME,
            "implementation_sha256": "a" * 64, "transform_sha256": "b" * 64,
            "dependencies": dependencies,
        })
        ledger_path = self.root / "feature.jsonl"
        def append_then_interrupt():
            append_snapshot_artifact(artifact, ledger_path)
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            dispatch_pending_research(root=self.root,
                                      feature_runner=append_then_interrupt,
                                      lease_seconds=0)
        state = json.loads((self.root / "state.json").read_text())
        pending = state["pending_research_tasks"][0]
        self.assertEqual(pending["status"], "RUNNING")
        self.assertEqual(len(ledger_path.read_text().splitlines()), 1)
        result = dispatch_pending_research(
            root=self.root, lease_seconds=600,
            feature_runner=lambda: append_snapshot_artifact(artifact, ledger_path))
        self.assertEqual(result["task_count"], 1)
        self.assertEqual(result["outcomes"][0]["result"]["status"], "IDEMPOTENT_REPLAY")
        self.assertEqual(len(ledger_path.read_text().splitlines()), 1)
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(state["pending_research_tasks"][0]["status"], "COMPLETED")
        self.assertEqual(len(state["completed_research_tasks"]), 1)

    def test_concurrent_dispatch_claims_task_once(self):
        _write_receipt(self.root, _snapshot(xau_fingerprint="9" * 32,
                                            xau_feature_fingerprint="8" * 32))
        process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME, root=self.root)
        started, release = Event(), Event()
        calls = []
        def slow_runner():
            calls.append("first")
            started.set()
            if not release.wait(timeout=3):
                raise TimeoutError("test runner release timed out")
            return {"status": "APPENDED"}
        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(dispatch_pending_research, root=self.root,
                                    feature_runner=slow_runner)
            self.assertTrue(started.wait(timeout=2))
            second = dispatch_pending_research(
                root=self.root, feature_runner=lambda: calls.append("duplicate"))
            release.set()
            first_result = first.result(timeout=3)
        self.assertEqual(second["task_count"], 0)
        self.assertEqual(first_result["task_count"], 1)
        self.assertEqual(calls, ["first"])

    def test_failed_research_attempt_is_persisted_then_retried(self):
        _write_receipt(self.root, _snapshot(xau_fingerprint="9" * 32,
                                            xau_feature_fingerprint="8" * 32))
        process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME, root=self.root)
        result = dispatch_pending_research(root=self.root,
                                           feature_runner=lambda: (_ for _ in ()).throw(
                                               RuntimeError("transient failure")))
        self.assertEqual(result["outcomes"][0]["status"], "RETRY_PENDING")
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(state["failed_research_tasks"][0]["error"], "transient failure")
        retry_at = datetime.fromisoformat(state["pending_research_tasks"][0]["next_retry_at_utc"])
        retried = dispatch_pending_research(
            root=self.root, now=retry_at + timedelta(seconds=1),
            feature_runner=lambda: {"status": "APPENDED"})
        self.assertEqual(retried["task_count"], 1)
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(len(state["failed_research_tasks"]), 1)
        self.assertEqual(state["failed_research_tasks"][0]["status"], "RECOVERED")
        self.assertEqual(len(state["completed_research_tasks"]), 1)

    def test_dispatch_rechecks_revoked_owner_authorization(self):
        _write_receipt(self.root, _snapshot(xau_fingerprint="9" * 32,
                                            xau_feature_fingerprint="8" * 32))
        process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME, root=self.root)
        (self.root / "EDA_MISSION.md").unlink()
        calls = []
        result = dispatch_pending_research(root=self.root,
                                           feature_runner=lambda: calls.append("ran"))
        self.assertEqual(result["task_count"], 0)
        self.assertEqual(calls, [])
        state = json.loads((self.root / "state.json").read_text())
        self.assertEqual(state["pending_research_tasks"][0]["status"], "BLOCKED")
        self.assertEqual(state["research_eligibility"]["tier1_snapshot_feature_refresh"]["status"],
                         "BLOCKED")

    def test_dispatch_respects_current_temporal_and_evaluation_dependencies(self):
        _write_receipt(self.root, _snapshot(xau_fingerprint="9" * 32,
                                            xau_feature_fingerprint="8" * 32))
        process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME, root=self.root)
        path = self.root / "state.json"
        state = json.loads(path.read_text())
        dependency = state["research_task_dependencies"]["tier1_snapshot_feature_refresh"]
        dependency["temporal"] = "BLOCKED; provider availability clock missing"
        dependency["evaluation"] = "BLOCKED; evaluation eligibility not verified"
        _atomic_json(path, state)
        calls = []
        result = dispatch_pending_research(root=self.root,
                                           feature_runner=lambda: calls.append("ran"))
        self.assertEqual(result["task_count"], 0)
        self.assertEqual(calls, [])
        state = json.loads(path.read_text())
        self.assertEqual(state["research_eligibility"]["tier1_snapshot_feature_refresh"]["status"],
                         "BLOCKED")
        blockers = {item["dependency"] for item in state["pending_external_dependencies"]
                    if item["task_id"] == "tier1_snapshot_feature_refresh"}
        self.assertEqual(blockers, {"TEMPORAL_AVAILABILITY_UNVERIFIED",
                                    "EVALUATION_ELIGIBILITY_NOT_MET"})

    def test_unknown_dependency_status_fails_closed(self):
        _write_receipt(self.root, _snapshot(xau_fingerprint="9" * 32,
                                            xau_feature_fingerprint="8" * 32))
        process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME, root=self.root)
        path = self.root / "state.json"
        state = json.loads(path.read_text())
        state["research_task_dependencies"]["tier1_snapshot_feature_refresh"][
            "temporal"] = {"status": "UNVERIFIED"}
        _atomic_json(path, state)
        calls = []
        result = dispatch_pending_research(root=self.root,
                                           feature_runner=lambda: calls.append("ran"))
        self.assertEqual(result["task_count"], 0)
        self.assertEqual(calls, [])
        state = json.loads(path.read_text())
        self.assertEqual(state["research_eligibility"]["tier1_snapshot_feature_refresh"]["status"],
                         "BLOCKED")

    def test_missing_dependency_status_fails_closed(self):
        _write_receipt(self.root, _snapshot(xau_fingerprint="9" * 32,
                                            xau_feature_fingerprint="8" * 32))
        process_terminal_run(RUN_ID, "success", _states(), end_date=END_TIME, root=self.root)
        path = self.root / "state.json"
        state = json.loads(path.read_text())
        state["research_task_dependencies"]["tier1_snapshot_feature_refresh"].pop("evaluation")
        _atomic_json(path, state)
        calls = []
        result = dispatch_pending_research(root=self.root,
                                           feature_runner=lambda: calls.append("ran"))
        self.assertEqual(result["task_count"], 0)
        self.assertEqual(calls, [])
        state = json.loads(path.read_text())
        self.assertEqual(state["research_eligibility"]["tier1_snapshot_feature_refresh"]["status"],
                         "BLOCKED")

    def test_tier1_operational_ledger_does_not_persist_source_close_values(self):
        dependencies = []
        for day in range(1, 22):
            value = float(day) + 0.125
            dependencies.append({"symbol": "XAUUSD", "trade_date": f"2026-10-{day:02d}",
                                 "close": value, "close_float_hex": value.hex(),
                                 "source": "tradingview", "provider_symbol": "OANDA:XAUUSD"})
        artifact = {"feature_id": "xauusd_snapshot_realized_volatility_20",
                    "last_dependency_date": dependencies[-1]["trade_date"],
                    "dependency_sha256": _sha(dependencies), "feature_value": 0.01,
                    "database_snapshot_id": "test", "feature_available_at": END_TIME,
                    "implementation_sha256": "a" * 64, "transform_sha256": "b" * 64,
                    "dependencies": dependencies}
        redacted = _redact_raw_dependency_values(artifact)
        ledger_path = self.root / "feature.jsonl"
        append_snapshot_artifact(redacted, ledger_path)
        persisted = json.loads(ledger_path.read_text().splitlines()[0])
        self.assertNotIn('"close"', ledger_path.read_text())
        self.assertNotIn('"close_float_hex"', ledger_path.read_text())
        self.assertEqual(persisted["snapshot_artifact"]["source_dependency_sha256"], _sha(dependencies))
        self.assertEqual(len(persisted["snapshot_artifact"]["dependencies"]), 21)


if __name__ == "__main__":
    unittest.main()
