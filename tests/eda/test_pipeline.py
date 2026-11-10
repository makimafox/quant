from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from quant.eda.pipeline import EDAConfig, _cost_sensitivity, _evaluate, _evaluate_external_holdout, _feature_catalog, _fit_garch11, _highly_correlated_pairs, _holm_adjust, _holm_adjust_garch_folds, _observed_clock_metadata, _persisted_garch_search_adjustment, _persisted_search_history_adjustment, _runtime_environment, _save_figure, _stationarity, _timing_schema_audit, _variance_break_diagnostics, _volatility_regime_diagnostics, add_bar_field_features, add_cross_asset_features, build_features, create_run_dir, load_series, pit_asof_join, run_eda, run_eda_horizons
from quant.eda.supplemental import (_save_distribution, audit_fred_vintage_snapshots,
                                    audit_historical_stationarity_search, audit_supplemental_inputs)
from quant.data.sources.tradingview_fetch import TradingViewSource


class EDAPipelineTests(unittest.TestCase):
    def fixture(self, path: Path, rows: int = 180) -> Path:
        dates = pd.date_range("2020-01-01", periods=rows, freq="B", tz="UTC")
        close = 100 * np.exp(np.cumsum(np.sin(np.arange(rows) / 4) * .002 + .0002))
        pd.DataFrame({"trade_date": dates.strftime("%Y-%m-%d"), "symbol": "TEST", "close": close}).to_csv(path, index=False)
        return path

    def test_external_holdout_embargo_adds_native_rows_after_label_interval_purge(self):
        dates = pd.date_range("2026-01-01", periods=95, freq="h", tz="UTC")
        values = np.sin(np.arange(95) / 3) + np.arange(95) * .001
        target = np.cos(np.arange(95) / 5) * .01
        all_rows = pd.DataFrame({"timestamp": dates, "signal": values,
                                 "future_log_return_1": target,
                                 "label_end": pd.Series(dates, index=range(95)).shift(-1)})
        development = all_rows.iloc[:80].copy()
        external = all_rows.iloc[80:].copy()

        no_embargo = _evaluate_external_holdout(development, external, ["signal"], horizon=1,
                                                embargo_native_observations=0)
        three_row_embargo = _evaluate_external_holdout(development, external, ["signal"], horizon=1,
                                                       embargo_native_observations=3)
        excess_embargo = _evaluate_external_holdout(development, external, ["signal"], horizon=1,
                                                    embargo_native_observations=100)

        no_embargo_feature = no_embargo["features"][0]
        embargo_feature = three_row_embargo["features"][0]
        self.assertEqual(no_embargo_feature["development_rows"], 79)
        self.assertEqual(embargo_feature["development_rows"], 76)
        self.assertEqual(no_embargo["embargo_native_observations"], 0)
        self.assertEqual(three_row_embargo["embargo_native_observations"], 3)
        self.assertEqual(embargo_feature["embargoed_native_origin_rows"], 3)
        self.assertEqual(no_embargo_feature["development_end"], dates[78].isoformat())
        self.assertEqual(embargo_feature["development_end"], dates[75].isoformat())
        self.assertEqual(excess_embargo["embargoed_native_origin_rows"], 79)
        self.assertEqual(excess_embargo["features"][0]["embargoed_native_origin_rows"], 79)
        self.assertEqual(excess_embargo["features"][0]["development_rows"], 0)

    def test_load_series_reports_provider_labels_without_upgrading_semantics(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.fixture(Path(temp) / "market.csv", rows=8)
            raw = pd.read_csv(path)
            raw["source"] = "tradingview"
            raw["provider_symbol"] = "OANDA:XAUUSD"
            raw["source_exchange"] = "OANDA"
            raw["source_interval"] = "1d"
            raw["provider_timestamp_raw"] = [f"provider-time-{i}" for i in range(len(raw))]
            raw.to_csv(path, index=False)
            frame, quality = load_series(EDAConfig(path, asset="TEST"))
            observed = quality["observed_provider_metadata"]
            self.assertEqual(observed["status"], "observed_labels_only")
            self.assertEqual(observed["fields"]["source_exchange"]["unique_values"], ["OANDA"])
            self.assertEqual(observed["fields"]["source_interval"]["present_rows"], 8)
            self.assertIn("not independently authenticated", observed["interpretation"])
            origins = observed["field_provenance"]
            self.assertEqual(origins["source_exchange"]["status"], "requested_value")
            self.assertEqual(origins["source_interval"]["status"], "requested_value")
            self.assertEqual(origins["provider_symbol"]["status"], "client_echo_of_requested_symbol")
            self.assertEqual(origins["provider_symbol"]["runtime_client_version"], _runtime_environment()["packages"]["tvDatafeed"])
            self.assertIsNone(origins["provider_symbol"]["record_generation_client_version"])
            self.assertIn("source file's generation version is unknown",
                          origins["provider_symbol"]["version_interpretation"])
            self.assertEqual(origins["provider_timestamp_raw"]["status"], "decoded_provider_timestamp_value")
            self.assertEqual(origins["provider_timestamp_raw"]["event_semantics"], "unknown")

    def test_holdout_collection_plan_is_fingerprinted_and_inventoried(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.fixture(root / "market.csv", rows=80)
            result = run_eda(EDAConfig(source, asset="TEST", horizon=5), root / "reports")
            plan_path = result["run_dir"] / "holdout_collection_plan.json"
            plan = json.loads(plan_path.read_text())
            manifest = json.loads((result["run_dir"] / "manifest.json").read_text())
            inventory = {item["path"]: item for item in manifest["output_inventory"]}
            self.assertEqual(plan["status"], "BLOCKED_NO_SEPARATE_HOLDOUT_SUPPLIED")
            self.assertEqual(plan["development_cutoff"], "2020-04-21T00:00:00+00:00")
            self.assertEqual(plan["development_input_sha256"], manifest["input"]["sha256"])
            self.assertEqual(plan["minimum_labeled_external_rows_per_feature"], 10)
            self.assertEqual(plan["minimum_contiguous_external_observations_for_ten_labels"], 15)
            self.assertIsNone(plan["separate_holdout_input"])
            self.assertIn("No separate holdout input", plan["blocking_evidence"])
            oanda = plan["provider_capture_guidance"]["oanda_v20"]
            self.assertIn("not evidence that the current TradingView/tvDatafeed file came from this API",
                          oanda["applicability"])
            self.assertIn("dailyAlignment", oanda["preserve_request_fields"])
            self.assertIn("candles[].complete", oanda["preserve_response_fields"])
            self.assertIn("not returned", oanda["clock_interpretation"]["available_at"])
            self.assertIn("Do not append or compare", oanda["equivalence_gate"])
            self.assertEqual(manifest["artifacts"]["holdout_collection_plan"], "holdout_collection_plan.json")
            self.assertEqual(inventory["holdout_collection_plan.json"]["sha256"], hashlib.sha256(plan_path.read_bytes()).hexdigest())

    def test_figure_save_failures_are_recorded_and_figures_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            fig, _ = __import__("matplotlib.pyplot", fromlist=["subplots"]).subplots()
            skipped = []
            with patch.object(fig, "savefig", side_effect=OSError("disk unavailable")):
                self.assertFalse(_save_figure(fig, path, "broken.png", skipped))
            self.assertEqual(skipped[0]["analysis"], "broken.png")
            self.assertIn("disk unavailable", skipped[0]["reason"])
            values = pd.Series([1., 2., 3.])
            with patch("matplotlib.figure.Figure.savefig", side_effect=OSError("disk unavailable")):
                self.assertFalse(_save_distribution(values, path, "supplemental.png", "title", "value"))
            self.assertFalse((path / "supplemental.png").exists())

    def test_failed_run_records_failure_manifest_without_success_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = self.fixture(root / "input.csv", rows=120)
            output_root = root / "reports/figures"
            with patch("quant.eda.pipeline._make_figures", side_effect=OSError("simulated figure backend failure")):
                with self.assertRaisesRegex(OSError, "simulated figure backend failure"):
                    run_eda(EDAConfig(input_path, asset="TEST"), output_root,
                            datetime(2026, 11, 5, 12, 34, 56, tzinfo=timezone.utc))
            run_dir = output_root / "2026-11-05_12-34-56"
            failure = json.loads((run_dir / "failure_manifest.json").read_text())
            self.assertEqual(failure["status"], "FAILED")
            self.assertEqual(failure["failed_phase"], "generating figures and diagnostics")
            self.assertEqual(failure["error_type"], "OSError")
            self.assertNotIn("manifest.json", {path.name for path in run_dir.iterdir()})
            self.assertEqual(failure["partial_output_inventory"], [])

    def test_invalid_input_fails_before_allocating_a_run_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = root / "bad.csv"
            pd.DataFrame({"wrong_date": ["2024-01-01"], "close": [1.0]}).to_csv(input_path, index=False)
            output_root = root / "reports/figures"
            with self.assertRaisesRegex(ValueError, "Missing required input columns"):
                run_eda(EDAConfig(input_path, asset="TEST"), output_root)
            self.assertFalse(output_root.exists())

    def test_final_manifest_commit_failure_records_partial_run_and_no_success_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = self.fixture(root / "input.csv", rows=120)
            output_root = root / "reports/figures"
            original_replace = Path.replace

            def fail_final_manifest(source, target):
                if source.name == ".manifest.json.tmp":
                    raise OSError("simulated manifest commit failure")
                return original_replace(source, target)

            with patch.object(Path, "replace", new=fail_final_manifest):
                with self.assertRaisesRegex(OSError, "simulated manifest commit failure"):
                    run_eda(EDAConfig(input_path, asset="TEST"), output_root,
                            datetime(2026, 11, 5, 12, 34, 57, tzinfo=timezone.utc))
            run_dir = output_root / "2026-11-05_12-34-57"
            failure = json.loads((run_dir / "failure_manifest.json").read_text())
            self.assertEqual(failure["status"], "FAILED")
            self.assertEqual(failure["failed_phase"], "writing provenance and final manifest")
            self.assertEqual(failure["error_type"], "OSError")
            self.assertEqual(failure["failure_manifest_write_mode"], "atomic")
            self.assertFalse((run_dir / "manifest.json").exists())
            partial = {item["path"]: item for item in failure["partial_output_inventory"]}
            self.assertIn("evaluation.json", partial)
            self.assertIn(".manifest.json.tmp", partial)
            for relative, record in partial.items():
                artifact = run_dir / relative
                self.assertEqual(record["bytes"], artifact.stat().st_size)
                self.assertEqual(record["sha256"], hashlib.sha256(artifact.read_bytes()).hexdigest())

    def test_failure_manifest_uses_direct_fallback_when_atomic_replace_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = self.fixture(root / "input.csv", rows=120)
            output_root = root / "reports/figures"
            original_replace = Path.replace

            def fail_failure_manifest(source, target):
                if source.name == ".failure_manifest.json.tmp":
                    raise OSError("simulated failure record commit failure")
                return original_replace(source, target)

            with patch.object(Path, "replace", new=fail_failure_manifest):
                with patch("quant.eda.pipeline._make_figures", side_effect=RuntimeError("original analysis error")):
                    with self.assertRaisesRegex(RuntimeError, "original analysis error"):
                        run_eda(EDAConfig(input_path, asset="TEST"), output_root,
                                datetime(2026, 11, 5, 12, 34, 58, tzinfo=timezone.utc))
            run_dir = output_root / "2026-11-05_12-34-58"
            failure = json.loads((run_dir / "failure_manifest.json").read_text())
            self.assertEqual(failure["error_type"], "RuntimeError")
            self.assertEqual(failure["error"], "original analysis error")
            self.assertEqual(failure["failure_manifest_write_mode"], "direct_fallback")
            self.assertEqual(failure["failure_manifest_atomic_write_error"]["type"], "OSError")
            self.assertFalse((run_dir / "manifest.json").exists())

    def test_pit_asof_join_blocks_future_missing_and_incomplete_records_and_selects_known_revision(self):
        decisions = pd.DataFrame({"symbol": ["X", "X", "X", "X"], "decision_at": [
            "2026-01-01T12:00:00Z", "2026-01-01T13:30:00Z",
            "2026-01-01T15:00:00Z", "2026-01-01T17:00:00Z"]})
        observations = pd.DataFrame({
            "symbol": ["X"] * 6,
            "event_at": ["2026-01-01T09:00:00Z", "2026-01-01T09:00:00Z",
                         "2026-01-01T11:00:00Z", "2026-01-01T18:00:00Z",
                         "2026-01-01T16:00:00Z", "2026-01-01T08:00:00Z"],
            "available_at": ["2026-01-01T10:00:00Z", "2026-01-01T13:00:00Z",
                             "2026-01-01T14:00:00Z", "2026-01-01T14:30:00Z",
                             "2026-01-01T16:00:00Z", None],
            "is_complete": [True, True, True, True, False, True],
            "value": [100., 101., 200., 300., 400., 50.],
        })
        result = pit_asof_join(decisions, observations, decision_time_column="decision_at",
                               event_time_column="event_at", available_at_column="available_at",
                               key_columns=["symbol"], value_columns=["value"],
                               complete_column="is_complete")
        self.assertEqual(result["value"].iloc[0], 100.)
        self.assertEqual(result["value"].iloc[1], 101.)
        self.assertEqual(result["value"].iloc[2], 200.)
        self.assertEqual(result["value"].iloc[3], 200.)
        self.assertEqual(result["pit_status"].tolist(), ["eligible_as_of_decision"] * 4)
        self.assertTrue((result["pit_available_at"] <= pd.to_datetime(result["decision_at"], utc=True)).all())
        self.assertTrue((result["pit_event_time"] <= pd.to_datetime(result["decision_at"], utc=True)).all())

    def test_pit_asof_join_fails_closed_on_naive_timestamps_and_ambiguous_revisions(self):
        decisions = pd.DataFrame({"symbol": ["X"], "decision_at": ["2026-01-01T12:00:00Z"]})
        observations = pd.DataFrame({"symbol": ["X"], "event_at": ["2026-01-01T09:00:00Z"],
                                     "available_at": ["2026-01-01T10:00:00Z"], "value": [1.]})
        naive = decisions.assign(decision_at="2026-01-01 12:00:00")
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            pit_asof_join(naive, observations, decision_time_column="decision_at", event_time_column="event_at",
                          available_at_column="available_at", key_columns=["symbol"], value_columns=["value"])
        duplicate = pd.concat([observations, observations], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "ambiguous duplicate"):
            pit_asof_join(decisions, duplicate, decision_time_column="decision_at", event_time_column="event_at",
                          available_at_column="available_at", key_columns=["symbol"], value_columns=["value"])

    def test_pit_asof_join_preserves_latest_source_null_with_explicit_missingness_flag(self):
        decisions = pd.DataFrame({"symbol": ["X"], "decision_at": ["2026-01-01T14:00:00Z"]})
        observations = pd.DataFrame({
            "symbol": ["X", "X"],
            "event_at": ["2026-01-01T09:00:00Z", "2026-01-01T09:00:00Z"],
            "available_at": ["2026-01-01T10:00:00Z", "2026-01-01T13:00:00Z"],
            "value": [5.0, np.nan],
        })
        result = pit_asof_join(decisions, observations, decision_time_column="decision_at",
                               event_time_column="event_at", available_at_column="available_at",
                               key_columns=["symbol"], value_columns=["value"])
        self.assertTrue(pd.isna(result["value"].iloc[0]))
        self.assertTrue(result["pit_value_missing_value"].iloc[0])
        self.assertEqual(result["pit_status"].iloc[0], "eligible_with_missing_values")

    def test_pit_asof_join_respects_publication_ingestion_and_vintage_clocks(self):
        decisions = pd.DataFrame({"series": ["CPI", "CPI", "CPI"], "decision_at": [
            "2026-02-10T12:00:00Z", "2026-02-10T15:00:00Z", "2026-02-10T18:00:00Z"]})
        observations = pd.DataFrame({
            "series": ["CPI"] * 4,
            "period_end": ["2026-01-31T00:00:00Z"] * 4,
            "published_at": ["2026-02-10T13:30:00Z", "2026-02-10T13:30:00Z",
                             "2026-02-10T13:30:00Z", None],
            "available_at": ["2026-02-10T13:35:00Z"] * 4,
            "ingested_at": ["2026-02-10T13:40:00Z", "2026-02-10T14:30:00Z",
                            "2026-02-10T17:00:00Z", "2026-02-10T10:00:00Z"],
            "vintage_id": ["initial", "revision_1", "revision_2", "missing_publication"],
            "value": [2.0, 2.1, 2.2, 9.9],
        })
        result = pit_asof_join(decisions, observations, decision_time_column="decision_at",
                               event_time_column="period_end", available_at_column="available_at",
                               published_at_column="published_at", ingested_at_column="ingested_at",
                               vintage_id_column="vintage_id", key_columns=["series"], value_columns=["value"])
        self.assertTrue(pd.isna(result["value"].iloc[0]))
        self.assertEqual(result["value"].iloc[1:].tolist(), [2.1, 2.2])
        self.assertEqual(result["pit_vintage_id"].tolist(), [None, "revision_1", "revision_2"])
        self.assertEqual(result["pit_status"].tolist(), ["no_eligible_observation"] * 1 +
                         ["eligible_as_of_decision"] * 2)
        self.assertTrue((result.loc[1:, "pit_known_at"] <=
                         pd.to_datetime(result.loc[1:, "decision_at"], utc=True)).all())

    def test_pit_asof_join_requires_declared_vintage_clock_columns(self):
        decisions = pd.DataFrame({"series": ["CPI"], "decision_at": ["2026-02-10T15:00:00Z"]})
        observations = pd.DataFrame({"series": ["CPI"], "period_end": ["2026-01-31T00:00:00Z"],
                                     "available_at": ["2026-02-10T13:35:00Z"], "value": [2.0]})
        with self.assertRaisesRegex(ValueError, "missing PIT columns"):
            pit_asof_join(decisions, observations, decision_time_column="decision_at",
                          event_time_column="period_end", available_at_column="available_at",
                          published_at_column="published_at", ingested_at_column="ingested_at",
                          vintage_id_column="vintage_id", key_columns=["series"], value_columns=["value"])

    def test_source_timing_schemas_match_current_market_macro_and_cot_headers(self):
        expected_missing = {
            "market": {"bar_open_time", "bar_close_time", "available_at", "is_complete", "revision_id"},
            "macro": {"published_at", "available_at", "vintage_id"},
            "cot": {"published_at", "available_at", "vintage_id"},
        }
        with tempfile.TemporaryDirectory() as temp:
            inputs = {
                "market": Path(temp) / "market.csv",
                "macro": Path(temp) / "macro.csv",
                "cot": Path(temp) / "cot.csv",
            }
            headers = {
                "market": ["trade_date", "symbol", "source", "open", "high", "low", "close", "volume"],
                "macro": ["obs_date", "series_id", "source", "value", "value_status"],
                "cot": ["report_date", "commodity", "market_name", "source", "net_speculative_position"],
            }
            for dataset, path in inputs.items():
                pd.DataFrame(columns=headers[dataset]).to_csv(path, index=False)
                audit = _timing_schema_audit(dataset, path)
                self.assertEqual(audit["status"], "BLOCKED_MISSING_REQUIRED_FIELDS")
                self.assertEqual(set(audit["missing_required_fields"]), expected_missing[dataset])

    def test_timestamp_order_and_duplicate_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.csv"
            self.fixture(path, 3)
            data = pd.read_csv(path).iloc[[1, 0, 2]]
            data.to_csv(path, index=False)
            frame, quality = load_series(EDAConfig(path, asset="TEST"))
            self.assertEqual(quality["out_of_order_transitions"], 1)
            self.assertTrue(frame["timestamp"].is_monotonic_increasing)
            data = pd.concat([data, data.iloc[[0]]])
            data.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate timestamps"):
                load_series(EDAConfig(path, asset="TEST"))

    def test_quality_audit_reports_ingestion_timing_without_claiming_availability(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "timing.csv"
            pd.DataFrame({"trade_date": ["2024-01-01", "2024-01-02"], "symbol": "TEST", "close": [1., 2.],
                          "source_timestamp_th": ["2024-01-01T07:00:00+07:00", "2024-01-02T07:00:00+07:00"],
                          "ingested_at": ["2024-01-01T02:00:00Z", "2024-01-01T23:00:00Z"]}).to_csv(path, index=False)
            frame, quality = load_series(EDAConfig(path, asset="TEST"))
            audit = quality["ingestion_timing_audit"]
            self.assertEqual(audit["status"], "completed")
            self.assertEqual(audit["paired_rows"], 2)
            self.assertEqual(audit["ingestion_mode"], "multiple_ingestion_timestamps")
            self.assertEqual(audit["source_timestamp_after_ingestion_rows"], 1)
            self.assertIn("snapshot age, not feed latency", audit["interpretation"])
            self.assertIn("not authenticated", audit["interpretation"])
            self.assertEqual(frame["source_timestamp_observed_raw"].tolist(),
                             ["2024-01-01T07:00:00+07:00", "2024-01-02T07:00:00+07:00"])
            self.assertEqual(frame["ingested_at_observed_raw"].tolist(),
                             ["2024-01-01T02:00:00Z", "2024-01-01T23:00:00Z"])
            profile = quality["timestamp_label_profile"]
            self.assertEqual(profile["status"], "OBSERVED_VALUES_ONLY")
            self.assertEqual(profile["source_timestamp_utc_hour_counts"], {"0": 2})
            self.assertEqual(profile["source_timestamp_utc_date_vs_label"],
                             {"before_label": 0, "same_utc_date": 2, "after_label": 0})
            self.assertIn("does not establish whether the field marks bar open", profile["interpretation"])
            naive = pd.read_csv(path)
            naive["source_timestamp_th"] = ["2024-01-01 00:00:00", "2024-01-02 00:00:00"]
            naive.to_csv(path, index=False)
            _, naive_quality = load_series(EDAConfig(path, asset="TEST"))
            naive_profile = naive_quality["timestamp_label_profile"]
            self.assertEqual(naive_profile["status"], "UNVERIFIED_TIMESTAMP_VALUES")
            self.assertEqual(naive_profile["naive_timestamp_rows"], 2)
            self.assertEqual(naive_profile["valid_timezone_aware_pairs"], 0)
            self.assertEqual(naive_profile["source_timestamp_utc_hour_counts"], {})

    def test_timestamp_profile_prefers_normalized_clock_when_raw_provider_clock_is_naive(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "timestamp_precedence.csv"
            pd.DataFrame({"trade_date": ["2024-01-02"], "symbol": ["TEST"], "close": [1.],
                          "provider_timestamp_raw": ["2024-01-01 23:00:00"],
                          "source_timestamp_th": ["2024-01-02T07:00:00+07:00"]}).to_csv(path, index=False)
            _, quality = load_series(EDAConfig(path, asset="TEST"))
            profile = quality["timestamp_label_profile"]
            self.assertEqual(profile["timestamp_column"], "source_timestamp_th")
            self.assertEqual(profile["valid_timezone_aware_pairs"], 1)
            self.assertEqual(profile["naive_timestamp_rows"], 0)
            self.assertEqual(profile["source_timestamp_utc_hour_counts"], {"0": 1})

    def test_row_level_source_audit_metadata_stays_aligned_when_rows_are_sorted(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out_of_order.csv"
            pd.DataFrame({
                "trade_date": ["2024-01-02", "2024-01-01"], "symbol": ["TEST", "TEST"],
                "close": [2.0, 1.0], "source": ["feed-b", "feed-a"],
                "source_timestamp_th": ["2024-01-02T07:00:00+07:00", "2024-01-01T07:00:00+07:00"],
                "ingested_at": ["2024-01-02T12:00:00Z", "2024-01-01T12:00:00Z"],
            }).to_csv(path, index=False)
            frame, quality = load_series(EDAConfig(path, asset="TEST"))
            self.assertEqual(frame["timestamp"].dt.strftime("%Y-%m-%d").tolist(), ["2024-01-01", "2024-01-02"])
            self.assertEqual(frame["source_identity_observed"].tolist(), ["feed-a", "feed-b"])
            self.assertEqual(frame["source_timestamp_observed_raw"].tolist(),
                             ["2024-01-01T07:00:00+07:00", "2024-01-02T07:00:00+07:00"])
            self.assertEqual(frame["ingested_at_observed_raw"].tolist(),
                             ["2024-01-01T12:00:00Z", "2024-01-02T12:00:00Z"])
            self.assertEqual(quality["out_of_order_transitions"], 1)

    def test_observed_clock_metadata_separates_ingestion_from_source_availability(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "market.csv"
            pd.DataFrame({"trade_date": ["2026-01-02", "2026-01-03"],
                          "source_timestamp_th": ["2026-01-02T07:00:00+07:00", "2026-01-03T07:00:00+07:00"],
                          "ingested_at": ["2026-01-04T00:00:00Z"] * 2}).to_csv(path, index=False)
            observed = _observed_clock_metadata(path, "trade_date", "source_timestamp_th")
            self.assertEqual(observed["date_label"]["status"], "observed_date_label")
            self.assertEqual(observed["date_label"]["minimum"], "2026-01-02")
            self.assertEqual(observed["source_timestamp"]["status"], "observed_timestamp_semantics_unverified")
            self.assertEqual(observed["source_timestamp"]["minimum"], "2026-01-02T07:00:00+07:00")
            self.assertEqual(observed["ingested_at"]["status"], "observed_ingestion_metadata")
            self.assertEqual(observed["ingested_at"]["unique_values"], 1)
            self.assertIn("not source publication", observed["ingested_at"]["interpretation"])

    def test_fred_vintage_audit_counts_revisions_without_promoting_date_to_availability(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            vintage_path = root / "vintages.csv"
            pd.DataFrame({
                "date": ["2024-01-01", "2024-01-01"], "value": ["100.0", "101.0"],
                "symbol": ["CPIAUCSL"] * 2, "source": ["fred"] * 2,
                "vintage_date": ["2024-01-15", "2024-02-01"],
                "vintage_id": ["CPIAUCSL:2024-01-15", "CPIAUCSL:2024-02-01"],
                "realtime_start": ["2024-01-15", "2024-02-01"],
                "realtime_end": ["2024-02-01", "9999-12-31"],
                "availability_status": ["date_level_vintage_intraday_publication_unknown"] * 2,
                "ingested_at": ["2024-02-02T00:00:00Z"] * 2,
            }).to_csv(vintage_path, index=False)
            audit = audit_fred_vintage_snapshots(vintage_path)
            self.assertEqual(audit["status"], "AUDITED")
            self.assertEqual(audit["observation_value_revised_across_supplied_snapshots"], 1)
            self.assertIsNone(audit["available_at"])
            self.assertEqual(audit["predictive_eligibility"], "BLOCKED")

            market_path = self.fixture(root / "market.csv", 120)
            run = run_eda(EDAConfig(market_path, asset="TEST", fred_vintages_input_path=vintage_path),
                          root / "figures")
            provenance = json.loads((run["run_dir"] / "source_provenance_pit.json").read_text())
            manifest = json.loads((run["run_dir"] / "manifest.json").read_text())
            self.assertEqual(provenance["datasets"]["fred_vintages"]["vintage_audit_status"], "AUDITED")
            self.assertEqual(provenance["datasets"]["fred_vintages"]["predictive_eligibility"], "BLOCKED")
            self.assertEqual(manifest["config"]["fred_vintages_input_path"], str(vintage_path.resolve()))
            self.assertEqual(manifest["fred_vintages_input"]["sha256"], hashlib.sha256(vintage_path.read_bytes()).hexdigest())
            self.assertEqual(manifest["fred_vintages_input"]["audit_status"], "AUDITED")
            self.assertEqual(manifest["artifacts"]["fred_vintage_audit"], "fred_vintage_audit.json")
            self.assertTrue((run["run_dir"] / "fred_vintage_audit.json").is_file())
            historical_audit = json.loads((run["run_dir"] / "legacy_stationarity_search_audit.json").read_text())
            self.assertEqual(historical_audit["status"], "AUDITED")
            self.assertEqual(manifest["artifacts"]["legacy_stationarity_search_audit"],
                             "legacy_stationarity_search_audit.json")

    def test_stationarity_diagnostics_avoid_statsmodels_result_mode_future_warning(self):
        _, warnings = _stationarity(pd.Series(np.random.default_rng(17).normal(0, .01, 500)))
        self.assertFalse(any("currently returns a plain tuple" in warning for warning in warnings))

    def test_squared_return_ljung_box_diagnostics_adjust_across_tested_lags(self):
        diagnostics, _ = _stationarity(pd.Series(np.random.default_rng(27).normal(0, .01, 500)))
        family = diagnostics["multiple_testing_adjustments"]["Ljung_Box_squared_returns"]
        tests = diagnostics["Ljung_Box_squared_returns"]
        self.assertEqual(family["adjustment"], "Holm-Bonferroni")
        self.assertEqual(family["hypothesis_count"], len(tests))
        self.assertEqual(family["hypothesis_count"], 3)
        self.assertEqual(len(family["hypotheses"]), 3)
        for test in tests.values():
            self.assertGreaterEqual(test["p_value_holm"], test["p_value"])
            self.assertIn(test["adjustment_input_status"],
                          {"reported_p_value", "conservative_p_equals_1_unavailable"})

    def test_historical_stationarity_sensitivities_are_adjusted_within_comparable_families(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stationarity.csv"
            pd.DataFrame([
                {"series": "close", "test": "ADF", "deterministic": "c", "role": "primary",
                 "p_value": .02, "p_value_relation": "approximate", "null_hypothesis": "unit root",
                 "provenance_status": "UNVERIFIED"},
                {"series": "close", "test": "ADF", "deterministic": "ct", "role": "sensitivity",
                 "p_value": .03, "p_value_relation": "approximate", "null_hypothesis": "unit root",
                 "provenance_status": "UNVERIFIED"},
                {"series": "close", "test": "KPSS", "deterministic": "c", "role": "primary",
                 "p_value": .01, "p_value_relation": "less than reported bound", "null_hypothesis": "stationary",
                 "provenance_status": "UNVERIFIED"},
                {"series": "close", "test": "KPSS", "deterministic": "ct", "role": "sensitivity",
                 "p_value": .01, "p_value_relation": "less than reported bound", "null_hypothesis": "trend stationary",
                 "provenance_status": "UNVERIFIED"},
                {"series": "return", "test": "KPSS", "deterministic": "c", "role": "primary",
                 "p_value": .10, "p_value_relation": "greater than reported bound", "null_hypothesis": "stationary",
                 "provenance_status": "UNVERIFIED"},
            ]).to_csv(path, index=False)
            result = audit_historical_stationarity_search(path)
        self.assertEqual(result["status"], "AUDITED")
        families = {(row["series"], row["test"], row["null_hypothesis"]): row for row in result["families"]}
        adf = families[("close", "ADF", "unit root")]["hypotheses"]
        self.assertEqual([item["holm_adjusted_p_value"] for item in adf], [.04, .04])
        kpss = families[("close", "KPSS", "stationary")]["hypotheses"]
        self.assertEqual([item["adjustment_input_p_value"] for item in kpss], [.01])
        self.assertEqual([item["holm_adjusted_p_value"] for item in kpss], [.01])
        trend_kpss = families[("close", "KPSS", "trend stationary")]["hypotheses"]
        self.assertEqual(len(trend_kpss), 1)
        self.assertEqual(trend_kpss[0]["holm_adjusted_p_value"], .01)
        bounded = families[("return", "KPSS", "stationary")]["hypotheses"][0]
        self.assertEqual(bounded["adjustment_input_p_value"], 1.0)
        self.assertEqual(bounded["holm_adjusted_p_value"], 1.0)

    def test_repository_stationarity_search_audit_covers_each_archived_test_variant(self):
        source = Path(__file__).resolve().parents[2] / "EDA/Time_Series/Stationarity_Tests.csv"
        result = audit_historical_stationarity_search(source)
        self.assertEqual(result["status"], "AUDITED")
        self.assertEqual(result["rows"], 10)
        families = {(row["series"], row["test"], row["null_hypothesis"]): row for row in result["families"]}
        self.assertEqual(len(families), 8)
        self.assertEqual(families[("close", "ADF", "unit root under specified deterministic terms")]["hypothesis_count"], 2)
        self.assertEqual(families[("log_price", "KPSS", "level stationarity")]["hypothesis_count"], 1)
        self.assertEqual(families[("close", "KPSS", "stationarity around deterministic linear trend")]["hypothesis_count"], 1)
        self.assertEqual(families[("log_return", "ADF", "unit root under specified deterministic terms")]["hypothesis_count"], 1)
        self.assertTrue(all(item["provenance_status"].startswith("UNVERIFIED")
                            for family in families.values() for item in family["hypotheses"]))

    def test_volatility_regime_diagnostics_summarize_state_transitions_and_episodes(self):
        frame = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=9, tz="UTC"),
                              "volatility_20": np.arange(9, dtype=float),
                              "high_volatility_regime": [0., 0., 1., 1., 1., 0., 1., 0., 0.]})
        result = _volatility_regime_diagnostics(frame)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["state_counts"], {"low_or_normal": 5, "high_volatility": 4})
        self.assertEqual(result["adjacent_observation_transition_counts"]["low_or_normal"],
                         {"low_or_normal": 2, "high_volatility": 2})
        self.assertEqual(result["episode_persistence"]["high_volatility"]["episode_count"], 2)
        self.assertEqual(result["episode_persistence"]["high_volatility"]["max_episode_observations"], 3)
        self.assertIn("not a formal latent-state", result["interpretation"])

    def test_variance_break_diagnostic_locates_synthetic_shift_without_inference(self):
        rng = np.random.default_rng(91)
        returns = np.concatenate([rng.normal(0, .01, 500), rng.normal(0, .05, 500)])
        frame = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=len(returns), tz="UTC"),
                              "close": 100 * np.exp(np.cumsum(returns))})
        result = _variance_break_diagnostics(frame)
        candidate = pd.Timestamp(result["candidate_split_before_timestamp"])
        self.assertEqual(result["status"], "completed")
        self.assertLess(abs((candidate - pd.Timestamp("2021-05-14", tz="UTC")).days), 50)
        self.assertGreater(result["right_to_left_mean_squared_return_ratio"], 10.)
        self.assertNotIn("p_value", result)
        self.assertIn("No p-value reported", result["inference"])

    def test_feature_lags_and_label_horizon_alignment(self):
        frame = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=70, tz="UTC"),
                              "close": np.exp(np.arange(70, dtype=float) / 100)})
        features = build_features(frame, horizon=3)
        # Feature at t excludes return t and only uses prices through t-1.
        self.assertTrue(pd.isna(features.loc[1, "return_lag_1"]))
        self.assertAlmostEqual(features.loc[2, "return_lag_1"], .01)
        self.assertAlmostEqual(features.loc[20, "future_log_return_3"], .03)
        self.assertEqual(features.loc[20, "label_start"], frame.loc[21, "timestamp"])
        self.assertEqual(features.loc[20, "label_end"], frame.loc[23, "timestamp"])
        self.assertTrue(features.tail(3)["future_log_return_3"].isna().all())
        self.assertTrue(features["decision_time"].isna().all())
        self.assertEqual(set(features["decision_time_status"]), {"unknown_source_availability"})
        self.assertFalse(features["decision_time"].equals(features["timestamp"]))

    def test_drawdown_and_abs_return_quantile_use_only_prior_observations(self):
        rng = np.random.default_rng(803)
        returns = rng.normal(0.0002, 0.01, 100)
        returns[22] = -0.05
        close = 100 * np.exp(np.cumsum(returns))
        frame = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=len(close), tz="UTC"),
                              "close": close})
        features = build_features(frame, horizon=1)
        dd_index = 25
        expected_drawdown = close[dd_index - 1] / np.max(close[dd_index - 20:dd_index]) - 1
        self.assertAlmostEqual(features.loc[dd_index, "drawdown_20"], expected_drawdown)
        self.assertTrue(features["drawdown_20"].iloc[:20].isna().all())

        return_series = pd.Series(np.log(frame["close"] / frame["close"].shift(1)))
        quantile_index = 61
        expected_quantile = return_series.iloc[quantile_index - 60:quantile_index].abs().quantile(.95)
        self.assertAlmostEqual(features.loc[quantile_index, "absolute_return_q95_60"], expected_quantile)
        self.assertTrue(features["absolute_return_q95_60"].iloc[:61].isna().all())
        catalog = {row["feature"]: row for row in _feature_catalog({"features": []}, 1, {}, features)}
        for name, expected_columns in (("drawdown_20", ["close"]),
                                       ("absolute_return_q95_60", ["close"])):
            self.assertEqual(catalog[name]["input_columns"], expected_columns)
            self.assertEqual(catalog[name]["predictive_eligibility"], "BLOCKED")
            self.assertEqual(catalog[name]["point_in_time_status"], "UNVERIFIED")
            self.assertEqual(catalog[name]["decision"], "exploratory_candidate_not_selected")
            self.assertTrue(catalog[name]["leakage_checks"])

        changed_drawdown = frame.copy()
        changed_drawdown.loc[dd_index, "close"] *= 1.7
        changed_drawdown_features = build_features(changed_drawdown, horizon=1)
        self.assertAlmostEqual(changed_drawdown_features.loc[dd_index, "drawdown_20"],
                               features.loc[dd_index, "drawdown_20"])
        changed_quantile = frame.copy()
        changed_quantile.loc[quantile_index, "close"] *= 1.7
        changed_quantile_features = build_features(changed_quantile, horizon=1)
        self.assertAlmostEqual(changed_quantile_features.loc[quantile_index, "absolute_return_q95_60"],
                               features.loc[quantile_index, "absolute_return_q95_60"])

    def test_calendar_features_are_cyclic_and_depend_only_on_timestamp(self):
        dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-02-01", "2024-02-02"], utc=True)
        frame = pd.DataFrame({"timestamp": dates, "close": [1., 2., 3., 4.]})
        features = build_features(frame)
        self.assertAlmostEqual(features.loc[0, "weekday_sin"], 0.)
        self.assertAlmostEqual(features.loc[0, "weekday_cos"], 1.)
        self.assertAlmostEqual(features.loc[2, "month_sin"], np.sin(2 * np.pi / 12))
        self.assertAlmostEqual(features.loc[2, "month_cos"], np.cos(2 * np.pi / 12))
        frame["close"] = [100., 20., 300., 40.]
        changed = build_features(frame)
        pd.testing.assert_frame_equal(features[["weekday_sin", "weekday_cos", "month_sin", "month_cos"]],
                                      changed[["weekday_sin", "weekday_cos", "month_sin", "month_cos"]])

    def test_walk_forward_purges_actual_label_intervals_with_missing_feature_rows(self):
        size = 600
        timestamps = pd.date_range("2020-01-01", periods=size, freq="B", tz="UTC")
        returns = np.sin(np.arange(size) / 7) * .004 + np.cos(np.arange(size) / 31) * .001
        close = 100 * np.exp(np.cumsum(returns))
        frame = build_features(pd.DataFrame({"timestamp": timestamps, "close": close}), horizon=3)
        frame["fixture_feature"] = np.sin(np.arange(size) / 11)
        frame.loc[::17, "fixture_feature"] = np.nan
        evaluation = _evaluate(frame, 3, ["fixture_feature"])
        self.assertEqual(evaluation["status"], "completed")
        folds = evaluation["folds"]
        self.assertEqual(len(folds), 3)
        for fold in folds:
            self.assertLess(fold["train_label_end"], fold["validation_label_start"])
        for left, right in zip(folds, folds[1:]):
            self.assertLess(left["validation_label_end"], right["validation_label_start"])
        self.assertLess(folds[-1]["validation_label_end"], evaluation["split"]["first_diagnostic_label_start"])
        self.assertGreaterEqual(folds[0]["purged_training_rows"], 1)

    def test_garch_variance_forecasts_are_fold_local_and_do_not_use_future_validation_data(self):
        rng = np.random.default_rng(52)
        size = 1200
        returns = np.zeros(size)
        variance = np.full(size, 1e-4)
        for index in range(1, size):
            variance[index] = 4e-6 + .08 * returns[index - 1] ** 2 + .88 * variance[index - 1]
            returns[index] = rng.normal(0, np.sqrt(variance[index]))
        frame = pd.DataFrame({"timestamp": pd.date_range("2018-01-01", periods=size, freq="B", tz="UTC"),
                              "close": 100 * np.exp(np.cumsum(returns))})
        features = build_features(frame, horizon=1)
        baseline = _evaluate(features, 1, ["return_lag_1"])
        volatility_eval = baseline["garch_volatility_oos"]
        self.assertEqual(volatility_eval["status"], "completed")
        self.assertTrue(all(row["status"] == "completed" for row in volatility_eval["folds"]))
        first = volatility_eval["folds"][0]
        self.assertIsNotNone(first["qlike_improvement_hac_statistic"])
        self.assertIsNotNone(first["qlike_improvement_p_value_holm"])
        cutoff = pd.Timestamp(baseline["folds"][0]["validation_label_end"])
        altered = frame.copy()
        altered.loc[altered["timestamp"] > cutoff, "close"] *= 1.8
        recomputed = _evaluate(build_features(altered, horizon=1), 1, ["return_lag_1"])
        altered_first = recomputed["garch_volatility_oos"]["folds"][0]
        self.assertAlmostEqual(first["garch_qlike"], altered_first["garch_qlike"], places=12)
        self.assertAlmostEqual(first["training_variance_baseline_qlike"],
                               altered_first["training_variance_baseline_qlike"], places=12)

    def test_cost_turnover_resets_at_validation_segment_boundaries(self):
        result = _cost_sensitivity(np.array([.01, .01, .01, .01]), np.array([1, 1, -1, -1]),
                                   cost_bps=(1,), segments=[(np.array([.01, .01]), np.array([1, 1])),
                                                           (np.array([.01, .01]), np.array([-1, -1]))])
        scenario = result["scenarios"][0]
        self.assertEqual(scenario["total_turnover_units"], 2.0)
        self.assertEqual(scenario["observations"], 4)

    def test_garch_qmle_returns_stationary_fit_and_conditional_volatility(self):
        rng = np.random.default_rng(31)
        size = 2500
        values = np.zeros(size)
        variance = np.full(size, 1e-4)
        for index in range(1, size):
            variance[index] = 4e-6 + .08 * values[index - 1] ** 2 + .88 * variance[index - 1]
            values[index] = rng.normal(0, np.sqrt(variance[index]))
        returns = pd.Series(values)
        result, conditional_volatility = _fit_garch11(returns)
        self.assertEqual(result["status"], "completed", result)
        self.assertLess(result["persistence"], 1)
        self.assertGreater(result["alpha_1"], 0)
        self.assertGreater(result["beta_1"], 0)
        self.assertTrue(conditional_volatility.notna().all())
        self.assertIn(result["distribution_comparison"]["selected_distribution"], {"gaussian", "student_t"})
        self.assertIn(result["models"]["gaussian"]["status"], {"completed", "skipped"})
        self.assertIn(result["models"]["student_t"]["status"], {"completed", "skipped"})

    def test_student_t_garch_is_selected_on_heavy_tailed_fixture(self):
        rng = np.random.default_rng(18)
        size, degrees = 2500, 5
        values = np.zeros(size)
        variance = np.full(size, 1e-4)
        standardized_t = np.sqrt((degrees - 2) / degrees)
        for index in range(1, size):
            variance[index] = 4e-6 + .08 * values[index - 1] ** 2 + .88 * variance[index - 1]
            values[index] = rng.standard_t(degrees) * standardized_t * np.sqrt(variance[index])
        result, _ = _fit_garch11(pd.Series(values))
        self.assertEqual(result["status"], "completed", result)
        self.assertEqual(result["distribution_comparison"]["selected_distribution"], "student_t")
        self.assertGreater(result["models"]["student_t"]["degrees_of_freedom"], 2)

    def test_feature_redundancy_uses_training_rows_and_threshold(self):
        base = np.linspace(-1, 1, 100)
        training = pd.DataFrame({"x": base, "x_copy": base * 2 + .001,
                                 "independent": np.sin(np.arange(100) * 1.7)})
        pairs = _highly_correlated_pairs(training, ["x", "x_copy", "independent"])
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0]["feature_a"], pairs[0]["feature_b"]), ("x", "x_copy"))
        self.assertGreaterEqual(abs(pairs[0]["training_correlation"]), .90)

    def test_holm_adjustment_keeps_unavailable_candidates_in_declared_family(self):
        candidates = [{"feature": "a", "status": "completed", "validation_loss_p_value": .01},
                      {"feature": "b", "status": "completed", "validation_loss_p_value": .04},
                      {"feature": "c", "status": "skipped", "validation_loss_p_value": None}]
        _holm_adjust(candidates)
        by_name = {item["feature"]: item for item in candidates}
        self.assertEqual(by_name["a"]["holm_adjustment_input_p_value"], .01)
        self.assertEqual(by_name["b"]["validation_loss_p_value_holm"], .08)
        self.assertEqual(by_name["c"]["holm_adjustment_input_p_value"], 1.0)
        self.assertEqual(by_name["c"]["validation_loss_p_value_holm"], 1.0)
        self.assertEqual(by_name["c"]["holm_adjustment_input_status"], "conservative_p_equals_1_unavailable")

    def test_holm_adjustment_accepts_explicit_raw_p_value_suite_records(self):
        hypotheses = [{"feature": "strong", "raw_p_value": .01},
                      {"feature": "weak", "raw_p_value": .2},
                      {"feature": "unavailable", "raw_p_value": None}]
        _holm_adjust(hypotheses)
        self.assertEqual([item["validation_loss_p_value_holm"] for item in hypotheses], [.03, .4, 1.0])

    def test_persisted_search_adjustment_includes_matching_prior_runs_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = root / "market.csv"
            input_path.write_text("observed input\n")
            digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
            prior = root / "2026-01-01_00-00-00"
            prior.mkdir()
            (prior / "manifest.json").write_text(json.dumps({
                "run_id": prior.name, "input": {"sha256": digest},
                "config": {"asset": "XAUUSD", "asset_column": "symbol", "date_column": "trade_date",
                           "value_column": "close", "horizon": 1}}))
            (prior / "evaluation.json").write_text(json.dumps({"target": "future_log_return_1", "features": [
                {"feature": "old_valid", "status": "completed", "validation_loss_p_value": .02},
                {"feature": "old_missing", "status": "skipped", "validation_loss_p_value": None}]}))
            unrelated = root / "2026-01-02_00-00-00"
            unrelated.mkdir()
            (unrelated / "manifest.json").write_text(json.dumps({
                "run_id": unrelated.name, "input": {"sha256": "different"},
                "config": {"asset": "XAUUSD", "asset_column": "symbol", "date_column": "trade_date",
                           "value_column": "close", "horizon": 1}}))
            (unrelated / "evaluation.json").write_text(json.dumps({"target": "future_log_return_1", "features": [
                {"feature": "unrelated", "status": "completed", "validation_loss_p_value": .001}]}))
            evaluation = {"target": "future_log_return_1", "features": [
                {"feature": "current", "status": "completed", "validation_loss_p_value": .03},
                {"feature": "current_missing", "status": "skipped", "validation_loss_p_value": None}]}
            summary = _persisted_search_history_adjustment(root, evaluation,
                                                          EDAConfig(input_path, asset="XAUUSD", horizon=1), digest)
            self.assertEqual(summary["matching_prior_run_count"], 1)
            self.assertEqual(summary["matching_prior_candidate_count"], 2)
            self.assertEqual(summary["family_hypothesis_count"], 4)
            self.assertEqual(evaluation["features"][0]["research_history_holm_p_value"], .09)
            self.assertEqual(evaluation["features"][1]["research_history_holm_p_value"], 1.0)

    def test_garch_fold_holm_adjustment_counts_unavailable_folds(self):
        folds = [{"status": "completed", "qlike_improvement_p_value": .01},
                 {"status": "skipped", "qlike_improvement_p_value": None}]
        _holm_adjust_garch_folds(folds)
        self.assertEqual(folds[0]["qlike_improvement_p_value_holm"], .02)
        self.assertEqual(folds[1]["qlike_improvement_p_value_holm"], 1.0)
        self.assertEqual(folds[1]["qlike_improvement_adjustment_input_status"],
                         "conservative_p_equals_1_unavailable")

    def test_persisted_garch_adjustment_uses_separate_matching_family(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = root / "market.csv"
            input_path.write_text("observed input\n")
            digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
            prior = root / "2026-01-01_00-00-00"
            prior.mkdir()
            (prior / "manifest.json").write_text(json.dumps({
                "run_id": prior.name, "input": {"sha256": digest},
                "config": {"asset": "XAUUSD", "asset_column": "symbol", "date_column": "trade_date",
                           "value_column": "close", "horizon": 1}}))
            (prior / "evaluation.json").write_text(json.dumps({"garch_volatility_oos": {"folds": [
                {"fold": 1, "status": "completed", "qlike_improvement_p_value": .02},
                {"fold": 2, "status": "skipped", "qlike_improvement_p_value": None}]}}))
            evaluation = {"garch_volatility_oos": {"folds": [
                {"fold": 1, "status": "completed", "qlike_improvement_p_value": .03},
                {"fold": 2, "status": "skipped", "qlike_improvement_p_value": None}]}}
            summary = _persisted_garch_search_adjustment(root, evaluation,
                                                         EDAConfig(input_path, asset="XAUUSD", horizon=1), digest)
            self.assertEqual(summary["family_hypothesis_count"], 4)
            self.assertEqual(summary["matching_prior_run_count"], 1)
            self.assertEqual(evaluation["garch_volatility_oos"]["folds"][0]["qlike_improvement_p_value_persisted_holm"], .09)
            self.assertEqual(evaluation["garch_volatility_oos"]["folds"][1]["qlike_improvement_p_value_persisted_holm"], 1.0)

    def test_mean_reversion_and_volatility_regime_features_are_past_only(self):
        frame = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=400, tz="UTC"),
                              "close": 100 * np.exp(np.cumsum(np.sin(np.arange(400) / 5) * .01))})
        baseline = build_features(frame, horizon=1)
        self.assertTrue(pd.isna(baseline.loc[19, "mean_reversion_z_20"]))
        self.assertTrue(np.isfinite(baseline.loc[20, "mean_reversion_z_20"]))
        self.assertTrue(pd.isna(baseline.loc[70, "high_volatility_regime"]))
        self.assertTrue(pd.notna(baseline.loc[100, "high_volatility_regime"]))
        changed_future = frame.copy()
        changed_future.loc[100:, "close"] *= 1.7
        recomputed = build_features(changed_future, horizon=1)
        for column in ("mean_reversion_z_20", "high_volatility_regime"):
            self.assertAlmostEqual(baseline.loc[100, column], recomputed.loc[100, column])

    def test_cross_asset_candidate_uses_only_strictly_prior_date_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "panel.csv"
            dates = pd.date_range("2024-01-01", periods=5, freq="D")
            panel = pd.DataFrame({"trade_date": list(dates) * 2,
                                  "symbol": ["GOLD"] * 5 + ["SILVER"] * 5,
                                  "close": [100, 101, 102, 103, 104, 10, 11, 12, 13, 14]})
            panel.to_csv(path, index=False)
            selected, _ = load_series(EDAConfig(path, asset="GOLD"))
            features, specs = add_cross_asset_features(build_features(selected, 1), EDAConfig(path, asset="GOLD"))
            column = "asset_return_SILVER"
            spread = "relative_return_spread_SILVER"
            self.assertIn(column, specs)
            self.assertIn(spread, specs)
            first_usable = features[column].first_valid_index()
            self.assertLess(features.loc[first_usable, f"{column}_source_timestamp"], features.loc[first_usable, "timestamp"])
            self.assertAlmostEqual(features.loc[first_usable, column], np.log(11 / 10))
            self.assertAlmostEqual(features.loc[first_usable, spread],
                                   features.loc[first_usable, "return_lag_1"] - features.loc[first_usable, column])
            altered = panel.copy()
            altered.loc[(altered["symbol"] == "SILVER") & (altered["trade_date"] >= dates[2]), "close"] *= 2
            altered.to_csv(path, index=False)
            _, _ = load_series(EDAConfig(path, asset="GOLD"))
            reloaded, _ = add_cross_asset_features(build_features(selected, 1), EDAConfig(path, asset="GOLD"))
            self.assertAlmostEqual(features.loc[2, spread], reloaded.loc[2, spread])

    def test_volume_candidate_is_lagged_and_requires_valid_source_values(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bars.csv"
            dates = pd.date_range("2024-01-01", periods=5, freq="D")
            pd.DataFrame({"trade_date": dates, "symbol": "TEST", "close": [10, 11, 12, 13, 14],
                          "volume": [100, 200, 300, 400, 500], "volume_status": "observed"}).to_csv(path, index=False)
            bars, _ = load_series(EDAConfig(path, asset="TEST"))
            features, specs, skipped = add_bar_field_features(build_features(bars, 1), EDAConfig(path, asset="TEST"))
            self.assertEqual(len(skipped), 1)
            self.assertEqual(skipped[0]["analysis"], "range_volatility_feature")
            self.assertTrue(pd.isna(features.loc[0, "log_volume_lag_1"]))
            self.assertAlmostEqual(features.loc[1, "log_volume_lag_1"], np.log(100))
            self.assertEqual(specs["log_volume_lag_1"]["input_columns"], ["volume"])
            pd.DataFrame({"trade_date": dates, "symbol": "TEST", "close": [10, 11, 12, 13, 14],
                          "volume": [100, 0, 300, 400, 500]}).to_csv(path, index=False)
            _, specs, skipped = add_bar_field_features(build_features(bars, 1), EDAConfig(path, asset="TEST"))
            self.assertFalse(specs)
            self.assertIn("non-positive", skipped[0]["reason"])

    def test_parkinson_range_volatility_uses_only_twenty_prior_valid_ohlc_bars(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ohlc.csv"
            dates = pd.date_range("2024-01-01", periods=32, freq="D")
            close = np.linspace(100.0, 110.0, len(dates))
            spread = np.linspace(.01, .04, len(dates))
            frame = pd.DataFrame({"trade_date": dates, "symbol": "TEST", "open": close,
                                  "high": close * (1 + spread), "low": close * (1 - spread),
                                  "close": close, "volume": np.arange(1, len(dates) + 1),
                                  "volume_status": "observed", "ohlc_valid": True})
            frame.to_csv(path, index=False)
            bars, _ = load_series(EDAConfig(path, asset="TEST"))
            features, specs, _ = add_bar_field_features(build_features(bars, 1), EDAConfig(path, asset="TEST"))
            name = "parkinson_volatility_20"
            self.assertIn(name, features)
            self.assertIn(name, specs)
            self.assertTrue(features[name].iloc[:20].isna().all())
            expected = np.sqrt(np.mean(np.log(frame["high"].iloc[:20] / frame["low"].iloc[:20]) ** 2) /
                               (4 * np.log(2)))
            self.assertAlmostEqual(features[name].iloc[20], expected)
            catalog = _feature_catalog({"features": []}, 1, specs, features)
            spec = next(row for row in catalog if row["feature"] == name)
            self.assertEqual(spec["formula"], specs[name]["formula"])
            self.assertEqual(spec["input_columns"], ["high", "low"])
            self.assertEqual(spec["predictive_eligibility"], "BLOCKED")
            self.assertEqual(spec["point_in_time_status"], "UNVERIFIED")
            self.assertEqual(spec["decision"], "exploratory_candidate_not_selected")
            self.assertIn("20 high/low ranges strictly before", spec["leakage_checks"][0])

            changed_future = frame.copy()
            changed_future.loc[20, "high"] *= 1.5
            changed_future.to_csv(path, index=False)
            changed, _, _ = add_bar_field_features(build_features(bars, 1), EDAConfig(path, asset="TEST"))
            self.assertAlmostEqual(changed[name].iloc[20], features[name].iloc[20])
            self.assertNotAlmostEqual(changed[name].iloc[21], features[name].iloc[21])

            invalid = frame.copy()
            invalid.loc[8, "ohlc_valid"] = False
            invalid.to_csv(path, index=False)
            invalid_features, _, _ = add_bar_field_features(build_features(bars, 1), EDAConfig(path, asset="TEST"))
            self.assertTrue(invalid_features[name].iloc[9:29].isna().all())

    def test_return_autocorrelation_uses_only_twenty_prior_returns(self):
        dates = pd.date_range("2024-01-01", periods=45, freq="D", tz="UTC")
        increments = np.array([.01, -.004, .007, -.002, .003] * 9)
        close = 100 * np.exp(np.cumsum(increments))
        frame = pd.DataFrame({"timestamp": dates, "close": close})
        features = build_features(frame)
        index = 21
        returns = np.log(frame["close"] / frame["close"].shift(1))
        expected = np.corrcoef(returns.iloc[index - 20:index - 1],
                               returns.iloc[index - 19:index])[0, 1]
        self.assertAlmostEqual(features.loc[index, "return_autocorr_20"], expected)
        self.assertTrue(features["return_autocorr_20"].iloc[:21].isna().all())

        changed = frame.copy()
        changed.loc[index:, "close"] *= 1.7
        changed_features = build_features(changed)
        self.assertAlmostEqual(changed_features.loc[index, "return_autocorr_20"], expected)
        item = next(row for row in _feature_catalog({"features": []}, 1, {}, features)
                    if row["feature"] == "return_autocorr_20")
        self.assertEqual(item["predictive_eligibility"], "BLOCKED")
        self.assertEqual(item["point_in_time_status"], "UNVERIFIED")
        self.assertIn("20 prior log returns", item["window"])

    def test_tradingview_naive_local_timestamps_fail_closed_at_dst_transitions(self):
        cases = ((datetime(2025, 11, 2, 1, 30), "Cannot infer dst time"),
                 (datetime(2025, 3, 9, 2, 30), "2025-03-09 02:30:00"))
        for local_time, error_text in cases:
            with self.subTest(local_time=local_time):
                source = TradingViewSource()
                source._tv = Mock()
                source._tv.get_hist.return_value = pd.DataFrame(
                    {"symbol": ["OANDA:XAUUSD"], "open": [100.], "high": [101.],
                     "low": [99.], "close": [100.5], "volume": [42.]},
                    index=pd.DatetimeIndex([local_time], name="datetime"))
                with patch("quant.data.sources.tradingview_fetch.tzlocal", return_value="America/New_York"):
                    with self.assertRaisesRegex(Exception, error_text):
                        source.fetch_raw("XAUUSD")

    def test_native_macro_cot_audits_preserve_grain_and_block_predictive_use(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            macro_path, cot_path = root / "macro.csv", root / "cot.csv"
            macro = pd.DataFrame({
                "obs_date": ["2024-01-01", "2024-01-02", "2024-02-01", "2024-03-01"],
                "series_id": ["DFII10", "DFII10", "CPIAUCSL", "CPIAUCSL"],
                "value": [1.8, np.nan, 300.0, 301.0],
                "value_status": ["observed", "source_missing", "observed", "observed"],
                "source": "fred", "source_obs_date": ["2024-01-01", "2024-01-02", "2024-02-01", "2024-03-01"],
            })
            macro.to_csv(macro_path, index=False)
            cot = pd.DataFrame({
                "report_date": pd.date_range("2024-01-02", periods=4, freq="7D").strftime("%Y-%m-%d"),
                "commodity": "GOLD", "market_name": "Gold fixture", "open_interest": [100] * 4,
                "net_speculative_position": [10, 12, 14, 16], "noncomm_long": [55, 56, 57, 58],
                "noncomm_short": [45, 44, 43, 42], "source": "cftc",
            })
            cot.to_csv(cot_path, index=False)
            figure_path = root / "figures"
            figure_path.mkdir()
            result = audit_supplemental_inputs(macro_path, cot_path, figure_path)
            self.assertEqual(result["datasets"]["macro"]["rows"], 4)
            self.assertTrue(result["datasets"]["macro"]["value_status_consistent"])
            self.assertEqual(result["descriptives"]["macro"]["DFII10"]["source_missing_values"], 1)
            self.assertEqual(result["datasets"]["cot"]["frequency_by_group"]["GOLD"]["inferred_label"], "weekly-like")
            self.assertTrue(result["datasets"]["cot"]["net_position_identity_valid"])
            self.assertEqual(len(result["blocked_feature_hypotheses"]), 4)
            self.assertTrue(all(item["oos_evidence"] is None for item in result["blocked_feature_hypotheses"]))
            self.assertTrue(any("point-in-time availability" in item["reason"] for item in result["skipped_analyses"]))
            self.assertTrue(result["figures"])
            market_path = self.fixture(root / "market.csv", 120)
            run = run_eda(EDAConfig(market_path, asset="TEST", macro_input_path=macro_path,
                                    cot_input_path=cot_path), root / "runs")
            provenance = json.loads((run["run_dir"] / "source_provenance_pit.json").read_text())
            cot_provenance = provenance["datasets"]["cot"]
            evidence = cot_provenance["provider_evidence"]
            self.assertEqual(evidence["provider"], "U.S. Commodity Futures Trading Commission")
            self.assertEqual(len(evidence["references"]), 3)
            self.assertEqual(cot_provenance["clocks"]["available_at"]["status"], "unknown")
            self.assertEqual(cot_provenance["predictive_eligibility"], "BLOCKED")
            self.assertIn("must not be assigned to report rows as available_at", evidence["inference"])

    def test_timezone_aware_run_id_collision_appends_unique_suffix_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            instant = datetime(2026, 11, 5, 12, 34, 56, tzinfo=timezone.utc)
            run_id, path = create_run_dir(Path(temp), instant)
            marker = path / "keep.txt"
            marker.write_text("preserve")
            self.assertEqual(run_id, "2026-11-05_12-34-56")
            second_id, second_path = create_run_dir(Path(temp), instant)
            self.assertEqual(second_id, "2026-11-05_12-34-56_01")
            self.assertNotEqual(path, second_path)
            self.assertEqual(marker.read_text(), "preserve")
            with self.assertRaisesRegex(ValueError, "timezone-aware"):
                create_run_dir(Path(temp), datetime(2026, 11, 5))

    def test_repeat_run_is_separate_and_deterministic(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = self.fixture(root / "input.csv", 120)
            start = datetime(2026, 11, 5, 12, 40, 0, tzinfo=timezone.utc)
            config = EDAConfig(input_path, asset="TEST", horizon=1)
            first = run_eda(config, root / "figures", start)
            original_manifest = (first["run_dir"] / "manifest.json").read_bytes()
            second = run_eda(config, root / "figures", start)
            self.assertEqual(second["run_id"], first["run_id"] + "_01")
            self.assertNotEqual(first["run_dir"], second["run_dir"])
            self.assertEqual(original_manifest, (first["run_dir"] / "manifest.json").read_bytes())
            self.assertEqual((first["run_dir"] / "candidate_features.csv").read_bytes(),
                             (second["run_dir"] / "candidate_features.csv").read_bytes())
            first_eval = json.loads((first["run_dir"] / "evaluation.json").read_text())
            second_eval = json.loads((second["run_dir"] / "evaluation.json").read_text())
            first_history = first_eval.pop("persisted_search_history_adjustment")
            second_history = second_eval.pop("persisted_search_history_adjustment")
            first_garch_history = first_eval.pop("persisted_garch_search_adjustment")
            second_garch_history = second_eval.pop("persisted_garch_search_adjustment")
            for evaluation in (first_eval, second_eval):
                for feature in evaluation.get("features", []):
                    feature.pop("research_history_holm_p_value", None)
                for fold in evaluation.get("garch_volatility_oos", {}).get("folds", []):
                    fold.pop("qlike_improvement_p_value_persisted_holm", None)
                    fold.pop("qlike_improvement_adjustment_input_p_value", None)
                    fold.pop("qlike_improvement_adjustment_input_status", None)
            self.assertEqual(first_eval, second_eval)
            self.assertEqual(first_history["matching_prior_run_count"], 0)
            self.assertEqual(second_history["matching_prior_run_count"], 1)
            self.assertEqual(first_garch_history["matching_prior_run_count"], 0)
            self.assertEqual(second_garch_history["matching_prior_run_count"], 1)

    def test_multi_horizon_suite_jointly_adjusts_and_refreshes_artifact_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = self.fixture(root / "input.csv", 150)
            run_eda(EDAConfig(input_path, asset="TEST", horizon=1), root / "figures")
            run_eda(EDAConfig(input_path, asset="TEST", horizon=10), root / "figures")
            results = run_eda_horizons(EDAConfig(input_path, asset="TEST"), root / "figures", [1, 5])
            self.assertEqual(len(results), 2)
            suite_ids = set()
            total_hypotheses = sum(len(result["evaluation"].get("features", [])) for result in results)
            for result in results:
                evaluation = json.loads((result["run_dir"] / "evaluation.json").read_text())
                manifest = json.loads((result["run_dir"] / "manifest.json").read_text())
                suite = evaluation["multi_horizon_search_adjustment"]
                suite_ids.add(suite["suite_id"])
                self.assertEqual(suite["horizons_native_observations"], [1, 5])
                self.assertEqual(suite["family_hypothesis_count"], total_hypotheses)
                self.assertTrue(all("multi_horizon_holm_p_value" in feature
                                    for feature in evaluation.get("features", [])))
                shortlist = json.loads((result["run_dir"] / "prioritized_shortlist.json").read_text())
                self.assertEqual(shortlist["multiplicity_context"]["multi_horizon_suite"]["suite_id"], suite["suite_id"])
                self.assertTrue(all("multi_horizon_holm_p_value" in candidate
                                    for candidate in shortlist["candidates"]))
                feature_evidence = {row["feature"]: row for row in evaluation["features"]}
                self.assertTrue(all(candidate["research_suite_history_holm_p_value"] ==
                                    feature_evidence[candidate["feature"]]["research_suite_history_holm_p_value"]
                                    for candidate in shortlist["candidates"]))
                self.assertEqual(shortlist["multiplicity_context"]["persisted_suite_history"]["family_hypothesis_count"],
                                 evaluation["persisted_suite_history_adjustment"]["family_hypothesis_count"])
                self.assertEqual(shortlist["multiplicity_context"]["persisted_suite_history"]["matching_prior_run_count"],
                                 evaluation["persisted_suite_history_adjustment"]["matching_prior_run_count"])
                self.assertEqual(manifest["multi_horizon_suite"]["suite_id"], suite["suite_id"])
                self.assertEqual(manifest["config"]["horizon"], evaluation["tested_search_space"]["horizon_native_observations"])
                inventory = {item["path"]: item for item in manifest["output_inventory"]}
                self.assertTrue(inventory)
                for relative, item in inventory.items():
                    artifact = result["run_dir"] / relative
                    self.assertEqual(artifact.stat().st_size, item["bytes"])
                    self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(), item["sha256"])
            self.assertEqual(len(suite_ids), 1)
            first_history = json.loads((results[0]["run_dir"] / "evaluation.json").read_text())[
                "persisted_suite_history_adjustment"]
            self.assertEqual(first_history["matching_prior_run_count"], 1)
            self.assertEqual(first_history["matching_prior_hypothesis_count"],
                             len(results[0]["evaluation"]["features"]))
            repeated = run_eda_horizons(EDAConfig(input_path, asset="TEST"), root / "figures", [1, 5])
            for result in repeated:
                evaluation = json.loads((result["run_dir"] / "evaluation.json").read_text())
                history = evaluation["persisted_suite_history_adjustment"]
                self.assertEqual(history["matching_prior_suite_count"], 1)
                self.assertEqual(history["matching_prior_run_count"], 3)
                self.assertEqual(history["matching_prior_hypothesis_count"],
                                 total_hypotheses + len(results[0]["evaluation"]["features"]))
                self.assertEqual(history["family_hypothesis_count"],
                                 2 * total_hypotheses + len(results[0]["evaluation"]["features"]))
                self.assertTrue(all("research_suite_history_holm_p_value" in feature
                                    for feature in evaluation["features"]))
            with self.assertRaisesRegex(ValueError, "distinct"):
                run_eda_horizons(EDAConfig(input_path), root / "invalid", [1, 1])

    def test_separate_later_holdout_is_status_only_and_never_scored(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            development_path = self.fixture(root / "development.csv", 260)
            development = pd.read_csv(development_path)
            last_date = pd.to_datetime(development["trade_date"]).max()
            dates = pd.bdate_range(last_date + pd.offsets.BDay(1), periods=90)
            last_close = float(development["close"].iloc[-1])
            increments = .001 * np.sin(np.arange(90) / 4) + .0002 * np.cos(np.arange(90) / 9)
            holdout = pd.DataFrame({"trade_date": dates, "symbol": "TEST",
                                    "close": last_close * np.exp(np.cumsum(increments)),
                                    "volume": 1000 + np.arange(90), "volume_status": "observed"})
            holdout_path = root / "holdout.csv"
            holdout.to_csv(holdout_path, index=False)
            result = run_eda(EDAConfig(development_path, asset="TEST", holdout_input_path=holdout_path),
                             root / "reports/figures")
            evaluation = result["evaluation"]
            external = evaluation["external_holdout"]
            fit_dataset = pd.read_csv(result["run_dir"] / "development_fit_dataset.csv")
            self.assertEqual(len(fit_dataset), evaluation["split"]["train_rows_final_fit"])
            self.assertTrue(fit_dataset["decision_time"].isna().all())
            self.assertEqual(set(fit_dataset["decision_time_status"]), {"unknown_source_availability"})
            self.assertLess(pd.to_datetime(fit_dataset["label_end"], utc=True).max(),
                            pd.to_datetime(evaluation["split"]["first_diagnostic_label_start"], utc=True))
            self.assertTrue(all(pd.api.types.is_numeric_dtype(fit_dataset[column])
                                for column in result["manifest"]["development_fit_dataset"]["features"]))
            self.assertEqual(result["manifest"]["development_fit_dataset"]["point_in_time_status"],
                             "unverified; source completion/availability and instrument provenance are not authenticated")
            self.assertEqual(external["status"], "STATUS_ONLY")
            self.assertEqual(external["coverage"]["rows"], len(holdout))
            self.assertEqual(external["coverage"]["overlap_rows_vs_development"], 0)
            self.assertEqual(external["performance_visibility"], "PROHIBITED_UNTIL_PRECOMMITTED_ONE_TIME_UNSEAL")
            collection_plan = json.loads((result["run_dir"] / "holdout_collection_plan.json").read_text())
            self.assertEqual(collection_plan["status"], "BLOCKED_HOLDOUT_SOURCE_AND_GOVERNANCE_UNVERIFIED")
            self.assertEqual(collection_plan["separate_holdout_input"]["sha256"],
                             hashlib.sha256(holdout_path.read_bytes()).hexdigest())
            self.assertEqual(collection_plan["separate_holdout_input"]["rows"], len(holdout))
            self.assertIn("cannot establish provider identity", collection_plan["blocking_evidence"])
            self.assertIn("no target", external["purpose"])
            self.assertEqual(result["manifest"]["external_holdout_input"]["role"],
                             "status-only input; performance evaluation requires sealed one-time protocol")
            candidate_rows = pd.read_csv(result["run_dir"] / "candidate_features.csv")
            self.assertEqual(len(candidate_rows), len(development))
            self.assertNotIn("external_holdout_scored_once", set(candidate_rows["evaluation_partition"]))
            self.assertEqual(len(evaluation["features"]), 19)
            overlapping = holdout.copy()
            overlapping.loc[0, "trade_date"] = development["trade_date"].iloc[-1]
            overlapping.to_csv(holdout_path, index=False)
            overlapping_result = run_eda(EDAConfig(development_path, asset="TEST", holdout_input_path=holdout_path),
                                         root / "overlap/figures")
            self.assertGreater(overlapping_result["evaluation"]["external_holdout"]["coverage"]["overlap_rows_vs_development"], 0)
            self.assertEqual(overlapping_result["evaluation"]["external_holdout"]["coverage"]["status"], "BLOCKED_STATUS_ONLY")

    def test_cli_pipeline_emits_headless_plots_manifest_and_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = self.fixture(root / "input.csv")
            source_data = pd.read_csv(input_path)
            source_data["source"] = "tradingview"
            source_data["ingested_at"] = "2026-11-05T12:00:00Z"
            source_data["provider_symbol"] = "OANDA:XAUUSD"
            source_data["source_exchange"] = "OANDA"
            source_data["source_interval"] = "1d"
            source_data["provider_timestamp_raw"] = "provider-wall-time"
            source_data.to_csv(input_path, index=False)
            result = run_eda(EDAConfig(input_path, asset="TEST", horizon=2), root / "reports/figures",
                             datetime(2026, 11, 5, 12, 34, 56, tzinfo=timezone.utc))
            run_dir = result["run_dir"]
            manifest = json.loads((run_dir / "manifest.json").read_text())
            self.assertEqual(manifest["run_id"], "2026-11-05_12-34-56")
            self.assertEqual(manifest["timezone"], "UTC")
            self.assertEqual(manifest["started_at"], "2026-11-05T12:34:56+00:00")
            runtime = manifest["runtime_environment"]
            self.assertEqual(runtime["python"], sys.version.split()[0])
            self.assertTrue(all(runtime["packages"].get(name) for name in
                                ("numpy", "pandas", "scipy", "matplotlib")))
            self.assertIn("statsmodels", runtime["packages"])
            self.assertTrue({"tvDatafeed", "yfinance", "requests"}.issubset(runtime["packages"]))
            inventory = {item["path"]: item for item in manifest["output_inventory"]}
            self.assertNotIn("manifest.json", inventory)
            for relative, record in inventory.items():
                artifact = run_dir / relative
                self.assertEqual(record["bytes"], artifact.stat().st_size)
                self.assertEqual(record["sha256"], hashlib.sha256(artifact.read_bytes()).hexdigest())
            self.assertIn("source_provenance_pit.json", inventory)
            candidate_rows = pd.read_csv(run_dir / "candidate_features.csv")
            audit_only_columns = {"source_identity_observed", "ingested_at_observed_raw", "provider_symbol_observed",
                                  "source_exchange_observed", "source_interval_observed", "provider_timestamp_observed_raw"}
            self.assertTrue(audit_only_columns.issubset(candidate_rows.columns))
            self.assertEqual(set(candidate_rows["source_exchange_observed"].dropna()), {"OANDA"})
            self.assertTrue(candidate_rows["provider_timestamp_observed_raw"].notna().all())
            self.assertTrue(audit_only_columns.isdisjoint(manifest["development_fit_dataset"]["features"]))
            fit_contract = manifest["development_fit_dataset"]
            self.assertTrue(audit_only_columns.issubset(fit_contract["metadata_columns"]))
            self.assertTrue(set(fit_contract["metadata_columns"]).isdisjoint(fit_contract["features"]))
            self.assertNotIn(fit_contract["target_column"], fit_contract["features"])
            self.assertEqual(fit_contract["target_column"], "future_log_return_2")
            fit_rows = pd.read_csv(run_dir / "development_fit_dataset.csv")
            self.assertTrue(audit_only_columns.issubset(fit_rows.columns))
            self.assertEqual(set(fit_rows["source_exchange_observed"].dropna()), {"OANDA"})
            provenance = json.loads((run_dir / "source_provenance_pit.json").read_text())
            self.assertEqual(provenance["overall_g1_source_provenance"], "UNVERIFIED")
            self.assertEqual(provenance["overall_g2_point_in_time"], "NO-GO")
            self.assertEqual(provenance["assembly_contract"]["function"], "quant.eda.pipeline.pit_asof_join")
            self.assertEqual(provenance["datasets"]["market"]["predictive_eligibility"], "BLOCKED")
            provider_metadata = provenance["datasets"]["market"]["observed_provider_metadata"]
            self.assertEqual(provider_metadata["status"], "observed_labels_only")
            self.assertEqual(provider_metadata["fields"]["source_exchange"]["unique_values"], ["OANDA"])
            self.assertEqual(provider_metadata["field_provenance"]["source_exchange"]["status"], "requested_value")
            self.assertEqual(provider_metadata["field_provenance"]["provider_symbol"]["status"],
                             "client_echo_of_requested_symbol")
            self.assertEqual(provider_metadata["field_provenance"]["provider_symbol"]["runtime_client_version"],
                             manifest["runtime_environment"]["packages"]["tvDatafeed"])
            self.assertIsNone(provider_metadata["field_provenance"]["provider_symbol"]["record_generation_client_version"])
            self.assertEqual(provider_metadata["field_provenance"]["provider_timestamp_raw"]["event_semantics"],
                             "unknown")
            self.assertEqual(provenance["datasets"]["market"]["session_timezone_and_bar_completion"],
                             "unknown; timestamp normalization does not authenticate session or finalization")
            provider_evidence = provenance["datasets"]["market"]["provider_evidence"]
            self.assertEqual(provider_evidence["status"], "context_only_not_feed_authentication")
            self.assertEqual(len(provider_evidence["references"]), 3)
            self.assertIn("do not establish the semantics", provider_evidence["inference"])
            self.assertEqual(provenance["datasets"]["market"]["predictive_eligibility"], "BLOCKED")
            market_contract = provenance["source_contracts"]["market"]
            self.assertEqual(market_contract["status"], "BLOCKED_MISSING_REQUIRED_FIELDS")
            self.assertEqual(set(market_contract["missing_required_fields"]),
                             {"bar_open_time", "bar_close_time", "available_at", "is_complete", "revision_id"})
            self.assertFalse(market_contract["fields"]["unverified_source_timestamp"]["required"])
            self.assertIn("not assumed", market_contract["fields"]["unverified_source_timestamp"]["meaning"])
            macro_contract = provenance["source_contracts"]["macro"]
            self.assertEqual(macro_contract["status"], "NOT_SUPPLIED")
            cot_contract = provenance["source_contracts"]["cot"]
            self.assertEqual(cot_contract["status"], "NOT_SUPPLIED")
            self.assertEqual(provenance["datasets"]["macro"]["source_status"], "NOT_SUPPLIED")
            self.assertEqual(provenance["datasets"]["external_holdout"]["source_status"], "NOT_SUPPLIED")
            self.assertIsNone(provenance["datasets"]["market"]["clocks"]["available_at"]["value"])
            source_root = Path(__file__).resolve().parents[2]
            code_hashes = manifest["implementation"]["sha256"]
            self.assertEqual(set(code_hashes), {f"src/quant/eda/{name}" for name in
                                                ("__init__.py", "cli.py", "pipeline.py", "supplemental.py",
                                                 "forward.py", "provenance_contract.py", "pit_features.py")})
            for relative_path, digest in code_hashes.items():
                self.assertEqual(digest, hashlib.sha256((source_root / relative_path).read_bytes()).hexdigest())
            upstream_hashes = manifest["upstream_data_implementation"]["sha256"]
            self.assertIn("src/quant/data/sources/tradingview_fetch.py", upstream_hashes)
            self.assertIn("src/quant/data/sources/fred_fetch.py", upstream_hashes)
            self.assertIn("src/quant/data/sources/cftc_fetch.py", upstream_hashes)
            for relative_path, digest in upstream_hashes.items():
                self.assertEqual(digest, hashlib.sha256((source_root / relative_path).read_bytes()).hexdigest())
            self.assertTrue((run_dir / "candidate_features.csv").is_file())
            self.assertTrue((run_dir / "return_outlier_flags.csv").is_file())
            self.assertTrue((run_dir / "evaluation.json").is_file())
            self.assertTrue((run_dir / "regime_diagnostics.json").is_file())
            self.assertTrue((run_dir / "break_diagnostics.json").is_file())
            self.assertTrue((run_dir / "seasonality_diagnostics.json").is_file())
            seasonality = json.loads((run_dir / "seasonality_diagnostics.json").read_text())
            self.assertEqual(len(seasonality["weekday"]), 7)
            self.assertEqual(len(seasonality["month"]), 12)
            self.assertEqual(sum(item["observations"] for item in seasonality["weekday"]), 179)
            self.assertIn("No exchange calendar", seasonality["interpretation"])
            regime_diagnostics = json.loads((run_dir / "regime_diagnostics.json").read_text())
            self.assertEqual(regime_diagnostics["status"], "completed")
            self.assertEqual(manifest["artifacts"]["regime_diagnostics"], "regime_diagnostics.json")
            self.assertEqual(manifest["artifacts"]["break_diagnostics"], "break_diagnostics.json")
            self.assertEqual(manifest["artifacts"]["seasonality_diagnostics"], "seasonality_diagnostics.json")
            fit_path = run_dir / manifest["artifacts"]["development_fit_dataset"]
            self.assertTrue(fit_path.is_file())
            fit_dataset = pd.read_csv(fit_path)
            self.assertEqual(len(fit_dataset), result["evaluation"]["split"]["train_rows_final_fit"])
            self.assertEqual(manifest["development_fit_dataset"]["rows"], len(fit_dataset))
            self.assertEqual(manifest["development_fit_dataset"]["target"], "future_log_return_2")
            self.assertEqual(manifest["development_fit_dataset"]["point_in_time_status"],
                             "unverified; source completion/availability and instrument provenance are not authenticated")
            skipped_reasons = {item["analysis"]: item["reason"] for item in manifest["skipped_analyses"]}
            self.assertIn("descriptive only", skipped_reasons["formal_regime_model"])
            catalog = json.loads((run_dir / "feature_catalog.json").read_text())
            shortlist = json.loads((run_dir / "prioritized_shortlist.json").read_text())
            self.assertEqual(shortlist["status"], "completed")
            self.assertEqual([row["rank"] for row in shortlist["candidates"]], list(range(1, 6)))
            self.assertEqual([row["feature"] for row in shortlist["candidates"]],
                             [row["feature"] for row in result["evaluation"]["features"][:5]])
            self.assertTrue(all(row["decision"] == "exploratory_research_queue_not_selected"
                                and row["formula"] and row["availability_lag"] and row["caveat"]
                                and row["research_history_holm_p_value"] is not None
                                for row in shortlist["candidates"]))
            self.assertEqual(shortlist["multiplicity_context"]["persisted_matching_history"]["matching_prior_run_count"], 0)
            contract_fields = {"source_dataset", "source_key", "source_grain", "units", "clock_semantics",
                               "structural_timing_status", "uses_only_prior_rows", "point_in_time_status",
                               "predictive_eligibility", "null_policy", "revision_policy", "expected_latency",
                               "compute_cost", "computational_cost", "missingness", "timing_assumption",
                               "expected_mechanism", "failure_modes", "leakage_checks", "label_interval", "execution_delay"}
            self.assertTrue(all(contract_fields.issubset(row) for row in catalog))
            self.assertTrue(all(row["expected_mechanism"] and row["failure_modes"] and row["leakage_checks"]
                                and row["timing_assumption"] and row["missingness"]["coverage"] is not None
                                and row["computational_cost"]["time_complexity"] == "O(n) over selected native observations"
                                for row in catalog))
            self.assertTrue(all(row["point_in_time_status"] == "UNVERIFIED" and
                                row["predictive_eligibility"] == "BLOCKED" for row in catalog))
            self.assertTrue(all(row["decision_time_column"] == "decision_time" and
                                row["decision_time_status"] == "unknown_source_availability" and
                                "not asserted to be a decision time" in row["origin_time_semantics"]
                                for row in catalog))
            self.assertEqual(next(row for row in catalog if row["feature"] == "weekday_sin")["structural_timing_status"],
                             "date_label_only")
            self.assertIn("No feature is selected", shortlist["selection_status"])
            self.assertEqual(manifest["artifacts"]["prioritized_shortlist"], "prioritized_shortlist.json")
            momentum_5 = next(row for row in catalog if row["feature"] == "momentum_5")
            self.assertEqual(momentum_5["coverage"]["total_rows"], 180)
            self.assertIn("validation_fold_1", momentum_5["coverage"]["by_partition"])
            self.assertLess(momentum_5["coverage"]["fraction_available"], 1.0)
            weekday = next(row for row in catalog if row["feature"] == "weekday_sin")
            self.assertEqual(weekday["input_columns"], ["timestamp"])
            self.assertIn("seasonality", weekday["rationale"])
            self.assertIn("timezone", weekday["caveat"])
            regime = next(row for row in catalog if row["feature"] == "high_volatility_regime")
            self.assertIn("volatility state", regime["rationale"])
            candidate_rows = pd.read_csv(run_dir / "candidate_features.csv")
            self.assertIn("evaluation_partition", candidate_rows)
            self.assertIn("development_training", set(candidate_rows["evaluation_partition"]))
            self.assertIn("validation_fold_1", set(candidate_rows["evaluation_partition"]))
            self.assertIn("previously_inspected_diagnostic_segment", set(candidate_rows["evaluation_partition"]))
            for figure in ("close_series.png", "returns_distribution.png", "rolling_volatility.png", "acf_returns.png",
                           "returns_qq.png", "pacf_returns.png", "volatility_regimes.png", "garch_conditional_volatility.png", "drawdown.png"):
                self.assertTrue((run_dir / figure).is_file(), figure)
                self.assertIn(f"{manifest['run_id']}/{figure}", manifest["generated_figures"])
            self.assertEqual(manifest["quality"]["rows"], 180)
            self.assertEqual(manifest["volatility_model"]["status"], "completed")
            self.assertTrue((run_dir / "volatility_model.json").is_file())
            self.assertEqual(result["evaluation"]["purge_observations"], 2)
            self.assertEqual(len(result["evaluation"]["folds"]), 3)
            family = result["evaluation"]["multiple_testing"]
            self.assertEqual(family["candidate_hypothesis_count"], len(result["evaluation"]["features"]))
            self.assertEqual(len(family["hypotheses"]), family["candidate_hypothesis_count"])
            self.assertEqual(result["evaluation"]["tested_search_space"]["horizon_native_observations"], 2)
            self.assertTrue(any("alternative horizons" in item for item in family["limitations"]))
            execution_timing = result["evaluation"]["execution_timing_assumption"]
            self.assertEqual(execution_timing["execution_delay"], "not modeled")
            self.assertIn("not executable P&L", execution_timing["limitation"])
            self.assertIn("diagnostic_rmse", result["evaluation"]["baseline"])
            self.assertNotIn("holdout_rmse", result["evaluation"]["baseline"])
            self.assertIn("diagnostic_rmse", result["evaluation"]["features"][0])
            self.assertNotIn("holdout_rmse", result["evaluation"]["features"][0])
            self.assertNotIn("holdout_start", result["evaluation"]["split"])
            self.assertGreater(result["evaluation"]["split"]["train_rows_final_fit"], 0)
            self.assertIn("previously inspected", result["evaluation"]["limitations"][0])
            feature = result["evaluation"]["features"][0]
            self.assertEqual(feature["fold_count"], 3)
            self.assertIn("validation_loss_p_value_holm", feature)
            self.assertIn("volatility_regime_stability", feature)
            self.assertIn("training-only 75th percentile", feature["volatility_regime_stability"]["state_definition"])
            self.assertTrue(all(fold["volatility_regime_metrics"]["status"] == "completed"
                                for fold in feature["folds"]))
            self.assertIn("no_change_baseline", result["evaluation"])
            self.assertIn("Holm adjustment", result["evaluation"]["multiple_testing_note"])
            self.assertEqual(result["evaluation"]["cost_sensitivity_assumptions"]["cost_grid_bps_per_unit_turnover"],
                             [0, 1, 5, 10, 20])
            self.assertIn("labels overlap", result["evaluation"]["cost_sensitivity_assumptions"]["overlapping_label_warning"])
            sensitivity = result["evaluation"]["features"][0]["cost_sensitivity"]["validation"]
            self.assertEqual(sensitivity["status"], "illustrative_only")
            scenario_net = [item["net_return_bps_per_observation"] for item in sensitivity["scenarios"]]
            self.assertTrue(all(left >= right for left, right in zip(scenario_net, scenario_net[1:])))
            self.assertGreaterEqual(sensitivity["scenarios"][0]["total_turnover_units"], 0)
            for fold in result["evaluation"]["folds"]:
                self.assertLess(fold["train_label_end"], fold["validation_label_start"])
                self.assertLess(fold["validation_label_end"], result["evaluation"]["split"]["first_diagnostic_label_start"])
                self.assertIn("training_feature_redundancy", fold)

    def test_documented_module_cli_creates_timestamped_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = self.fixture(root / "input.csv", 120)
            macro_path = root / "macro.csv"
            pd.DataFrame({"obs_date": ["2024-01-01", "2024-01-02"], "series_id": "DFF",
                          "value": [5.0, 5.1], "value_status": "observed", "source": "fred",
                          "source_obs_date": ["2024-01-01", "2024-01-02"]}).to_csv(macro_path, index=False)
            cot_path = root / "cot.csv"
            pd.DataFrame({"report_date": pd.date_range("2024-01-02", periods=3, freq="7D"),
                          "commodity": "GOLD", "market_name": "Gold fixture", "open_interest": [100] * 3,
                          "net_speculative_position": [10, 12, 14], "noncomm_long": [55, 56, 57],
                          "noncomm_short": [45, 44, 43], "source": "cftc"}).to_csv(cot_path, index=False)
            development = pd.read_csv(input_path)
            holdout_dates = pd.bdate_range(pd.to_datetime(development["trade_date"]).max() + pd.offsets.BDay(1), periods=40)
            holdout_path = root / "holdout.csv"
            pd.DataFrame({"trade_date": holdout_dates, "symbol": "TEST",
                          "close": float(development["close"].iloc[-1]) * np.exp(np.cumsum(np.sin(np.arange(40) / 4) * .001))}).to_csv(holdout_path, index=False)
            output = root / "reports/figures"
            repo = Path(__file__).resolve().parents[2]
            completed = subprocess.run([sys.executable, "-m", "quant.eda.cli", "--input", str(input_path),
                                        "--date-column", "trade_date", "--value-column", "close",
                                        "--asset-column", "symbol", "--asset", "TEST",
                                        "--macro-input", str(macro_path), "--cot-input", str(cot_path),
                                        "--holdout-input", str(holdout_path),
                                        "--output-root", str(output)],
                                       cwd=repo, check=True, text=True, capture_output=True)
            self.assertIn("EDA run", completed.stdout)
            log_records = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
            self.assertEqual([record["event"] for record in log_records], ["run_completed"])
            self.assertEqual(log_records[0]["run_id"], next(output.iterdir()).name)
            runs = list(output.iterdir())
            self.assertEqual(len(runs), 1)
            self.assertRegex(runs[0].name, r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d$")
            self.assertTrue((runs[0] / "manifest.json").is_file())
            self.assertTrue((runs[0] / "evaluation.json").is_file())
            self.assertTrue(any(runs[0].glob("*.png")))
            manifest = json.loads((runs[0] / "manifest.json").read_text())
            self.assertEqual(set(manifest["supplemental_datasets"]), {"macro", "cot"})
            self.assertEqual(manifest["blocked_feature_hypotheses"], 3)
            self.assertIsNotNone(manifest["external_holdout_input"])
            self.assertEqual(len(manifest["config_sha256"]), 64)
            self.assertTrue((runs[0] / "point_in_time_audit.json").is_file())
            self.assertEqual(manifest["point_in_time_audit"]["overall_predictive_eligibility"], "BLOCKED")
            pit_audit = json.loads((runs[0] / "point_in_time_audit.json").read_text())
            self.assertNotIn("row_statuses", pit_audit["market_time_contract"])
            self.assertEqual(pit_audit["market_time_contract"]["row_status_summary"]["rows_audited"], 120)
            evaluation = json.loads((runs[0] / "evaluation.json").read_text())
            self.assertEqual(evaluation["external_holdout"]["status"], "STATUS_ONLY")
            self.assertNotIn("features", evaluation["external_holdout"])
            self.assertTrue((runs[0] / "supplemental_eda.json").is_file())
            self.assertTrue((runs[0] / "blocked_feature_hypotheses.json").is_file())

    def test_cli_emits_structured_failure_event_and_preserves_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = root / "bad.csv"
            pd.DataFrame({"time": ["2020-01-01"], "price": [1.0]}).to_csv(input_path, index=False)
            repo = Path(__file__).resolve().parents[2]
            completed = subprocess.run([sys.executable, "-m", "quant.eda.cli", "--input", str(input_path),
                                        "--output-root", str(root / "reports")], cwd=repo,
                                       check=False, text=True, capture_output=True)
            self.assertNotEqual(completed.returncode, 0)
            records = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
            self.assertEqual(records, [{"error_message": "Missing required input columns: trade_date, close, symbol",
                                        "error_type": "ValueError", "event": "run_failed",
                                        "level": "error", "message": "EDA run failed"}])
            self.assertIn("Missing required input columns", completed.stderr)

    def test_missing_columns_and_unsupported_plot_inputs_record_reasons(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "bad.csv"
            pd.DataFrame({"time": ["2020-01-01"], "price": [1]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Missing required input columns"):
                load_series(EDAConfig(path))
            tiny = root / "tiny.csv"
            self.fixture(tiny, 2)
            result = run_eda(EDAConfig(tiny, asset="TEST", rolling_window=20), root / "figures",
                             datetime(2026, 11, 5, 12, 35, 0, tzinfo=timezone.utc))
            skipped = {row["analysis"]: row["reason"] for row in result["manifest"]["skipped_analyses"]}
            self.assertIn("rolling_volatility.png", skipped)
            self.assertIn("acf_returns.png", skipped)
            self.assertFalse((result["run_dir"] / "rolling_volatility.png").exists())


if __name__ == "__main__":
    unittest.main()
