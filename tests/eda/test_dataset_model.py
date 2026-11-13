from __future__ import annotations

import json
import hashlib
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant.eda.datasets import export_dataset
from quant.eda.datasets import inspect_dataset_readiness
from quant.eda.datasets.contract import _validate_feature_readiness_rows, load_dataset
from quant.eda.features.registry import FEATURE_REGISTRY_VERSION
from quant.models.baseline import (
    _block_bootstrap_metric_intervals,
    _block_bootstrap_block_length_sensitivity,
    _fold_local_regime_metrics,
    _hac_mse_improvement_sensitivity,
    _block_bootstrap_spearman_interval,
    _illustrative_portfolio_scenarios,
    _maximum_target_overlap_span,
    predict_with_artifact,
    train_baseline,
)
from quant.eda.forward import create_precommit_protocol
from quant.eda.acquisition.contracts import EvidenceClaim, sign_evidence_claim

TEST_REVIEWER_KEY_ID = "dataset-model-test-reviewer"
TEST_REVIEWER_SECRET = "test-only-secret-do-not-use-in-production"


class DatasetModelContractTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        index = pd.RangeIndex(30)
        decision_time = pd.date_range("2024-01-01", periods=30, tz="UTC")
        self.x = pd.DataFrame({"lag_return": np.linspace(-0.03, 0.03, 30),
                               "volatility": np.linspace(0.01, 0.04, 30)}, index=index)
        self.y = pd.Series(0.2 * self.x["lag_return"] - 0.1 * self.x["volatility"], index=index)
        self.meta = pd.DataFrame({"decision_time": decision_time.astype(str),
                                  "feature_available_at": decision_time.astype(str),
                                  "event_start_time": (decision_time - pd.Timedelta(hours=1)).astype(str),
                                  "event_end_time": decision_time.astype(str),
                                  "target_end_time": (decision_time + pd.Timedelta(hours=12)).astype(str),
                                  "label_available_at": (decision_time + pd.Timedelta(hours=12, minutes=1)).astype(str),
                                  "target_horizon_observations": 1,
                                  "run_id": "fixture_run",
                                  "config_version": "fixture_v1",
                                  "source_id": "seeded_synthetic_fixture",
                                  "instrument_id": "SYNTHETIC",
                                  "instrument": "SYNTHETIC"}, index=index)

    def test_export_hashes_and_demo_warning(self):
        destination = self.root / "demo"
        contract = export_dataset(self.x, self.y, self.meta, destination)
        self.assertEqual(contract["status"], "ENGINEERING_DEMO")
        self.assertEqual(contract["warning"], "NOT VALIDATED / NOT FOR TRADING")
        split = json.loads((destination / "development_split.json").read_text())
        self.assertEqual(contract["contract_version"], "1.6.0")
        self.assertEqual(contract["research_classification"], "SYNTHETIC_TEST")
        self.assertIn("event_start_time", contract["row_metadata_schema"]["required_per_row"])
        self.assertIn("target_horizon_observations", contract["row_metadata_schema"]["required_per_row"])
        self.assertEqual(contract["feature_registry"]["version"], FEATURE_REGISTRY_VERSION)
        self.assertEqual(contract["feature_registry"]["feature_columns"], list(self.x.columns))
        self.assertEqual(contract["feature_registry"]["unregistered_feature_columns"],
                         ["lag_return", "volatility"])
        dataset_manifest = json.loads((destination / "manifest.json").read_text())
        self.assertEqual(dataset_manifest["feature_registry_version"], contract["feature_registry"]["version"])
        self.assertEqual(dataset_manifest["feature_registry_catalog_sha256"],
                         contract["feature_registry"]["catalog_sha256"])
        self.assertEqual(dataset_manifest["research_classification"], "SYNTHETIC_TEST")
        self.assertEqual(split["schema_version"], "1.0.0")
        self.assertEqual(contract["development_split"]["sha256"],
                         hashlib.sha256((destination / "development_split.json").read_bytes()).hexdigest())
        loaded_x, loaded_y, loaded_meta, _ = load_dataset(destination)
        self.assertEqual(loaded_x.shape, self.x.shape)
        self.assertEqual(len(loaded_y), len(loaded_meta))
        (destination / "X.csv").write_text("corrupt\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_dataset(destination)

    def test_export_preserves_nan_and_records_aligned_missingness_flags_and_policies(self):
        features = self.x.copy()
        features.loc[3, "lag_return"] = np.nan
        destination = self.root / "missingness_demo"
        contract = export_dataset(features, self.y, self.meta, destination)
        self.assertEqual(contract["contract_version"], "1.6.0")
        self.assertEqual(contract["missingness"]["missing_count_by_feature"]["lag_return"], 1)
        self.assertEqual(contract["missingness"]["rows_with_any_missing_feature"], 1)
        self.assertIn("never impute or forward-fill", contract["missingness"]["policy"])
        loaded_x, _, loaded_metadata, _ = load_dataset(destination)
        self.assertTrue(np.isnan(loaded_x.loc[3, "lag_return"]))
        self.assertEqual(loaded_metadata.loc[3, "missing__lag_return"], 1)
        self.assertEqual(loaded_metadata.loc[2, "missing__lag_return"], 0)
        output = self.root / "missingness_training"
        card = train_baseline(destination, output, model="ridge")
        self.assertEqual(card["preprocessing"],
                         "training-fold median imputation and standardization fit on chronological training rows only")
        self.assertAlmostEqual(card["imputation_values"][0],
                               float(np.median(features["lag_return"].iloc[:24].dropna())), places=15)
        replay = predict_with_artifact(output / "model_artifact.json", features.iloc[24:])
        recorded = pd.read_csv(output / "predictions.csv")["predicted"].to_numpy()
        np.testing.assert_allclose(replay, recorded, rtol=0, atol=1e-15)

        metadata_path = destination / "metadata.csv"
        altered_metadata = pd.read_csv(metadata_path)
        altered_metadata.loc[3, "missing__lag_return"] = 0
        altered_metadata.to_csv(metadata_path, index=False)
        contract_path = destination / "contract.json"
        altered_contract = json.loads(contract_path.read_text())
        altered_contract["files"]["metadata.csv"] = {
            "sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "bytes": metadata_path.stat().st_size,
        }
        contract_path.write_text(json.dumps(altered_contract, indent=2, sort_keys=True) + "\n")
        manifest_path = destination / "manifest.json"
        altered_manifest = json.loads(manifest_path.read_text())
        for relative in ("metadata.csv", "contract.json"):
            path = destination / relative
            altered_manifest["artifacts"][relative] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
            }
        manifest_path.write_text(json.dumps(altered_manifest, indent=2, sort_keys=True) + "\n")
        with self.assertRaisesRegex(ValueError, "missingness flag does not match"):
            load_dataset(destination)

    def test_export_freezes_development_split_and_training_uses_it(self):
        destination = self.root / "frozen_split_dataset"
        export_dataset(self.x, self.y, self.meta, destination, development_train_fraction=0.7)
        split = json.loads((destination / "development_split.json").read_text())
        self.assertEqual(split["final_development_split"]["train_row_indices"], list(range(21)))
        self.assertEqual(split["final_development_split"]["evaluation_row_indices"], list(range(21, 30)))
        loaded = load_dataset(destination)
        self.assertEqual(json.loads((destination / "development_split.json").read_text())[
            "train_fraction_before_label_purge"], 0.7)
        card = train_baseline(destination, self.root / "frozen_split_model", model="ridge")
        self.assertEqual(card["train_fraction"], 0.7)
        with self.assertRaisesRegex(ValueError, "immutable dataset development split"):
            train_baseline(destination, self.root / "mismatched_split_model", model="ridge", train_fraction=0.8)
        split_path = destination / "development_split.json"
        split_path.write_text(split_path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            load_dataset(destination)

    def test_loader_keeps_read_compatibility_with_version_1_0_contracts(self):
        destination = self.root / "legacy_v1_dataset"
        export_dataset(self.x, self.y, self.meta, destination)
        metadata_path = destination / "metadata.csv"
        metadata = pd.read_csv(metadata_path)
        legacy_columns = ["decision_time", "feature_available_at", "target_end_time", "label_available_at",
                          "source_id", "instrument_id", "instrument"]
        metadata = metadata.loc[:, legacy_columns]
        metadata.to_csv(metadata_path, index=False)
        contract_path = destination / "contract.json"
        contract = json.loads(contract_path.read_text())
        contract["contract_version"] = "1.0.0"
        contract["metadata_columns"] = legacy_columns
        contract.pop("missingness")
        contract.pop("development_split")
        contract.pop("feature_registry")
        contract.pop("row_metadata_schema")
        contract["files"]["metadata.csv"] = {
            "sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "bytes": metadata_path.stat().st_size,
        }
        contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
        manifest_path = destination / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["contract_version"] = "1.0.0"
        manifest.pop("feature_registry_version")
        manifest.pop("feature_registry_catalog_sha256")
        manifest["artifacts"].pop("development_split.json")
        for relative in ("metadata.csv", "contract.json"):
            path = destination / relative
            manifest["artifacts"][relative] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
            }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        loaded = load_dataset(destination)
        self.assertEqual(loaded[3]["contract_version"], "1.0.0")
        self.assertEqual(list(loaded[2].columns), legacy_columns)

    def test_loader_keeps_read_compatibility_with_version_1_3_contracts(self):
        destination = self.root / "legacy_1_3"
        export_dataset(self.x, self.y, self.meta, destination)
        metadata_path = destination / "metadata.csv"
        metadata = pd.read_csv(metadata_path).drop(columns=[
            "event_start_time", "event_end_time", "target_horizon_observations", "run_id", "config_version",
        ])
        metadata.to_csv(metadata_path, index=False)
        contract_path = destination / "contract.json"
        contract = json.loads(contract_path.read_text())
        contract["contract_version"] = "1.3.0"
        contract.pop("feature_registry")
        contract.pop("row_metadata_schema")
        contract["metadata_columns"] = list(metadata.columns)
        contract["files"]["metadata.csv"] = {
            "sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "bytes": metadata_path.stat().st_size,
        }
        contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
        manifest_path = destination / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["contract_version"] = "1.3.0"
        manifest.pop("feature_registry_version")
        manifest.pop("feature_registry_catalog_sha256")
        for relative in ("metadata.csv", "contract.json"):
            path = destination / relative
            manifest["artifacts"][relative] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
            }
        manifest["artifacts"]["contract.json"] = {
            "sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
            "bytes": contract_path.stat().st_size,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

        loaded = load_dataset(destination)
        self.assertEqual(loaded[3]["contract_version"], "1.3.0")
        self.assertEqual(loaded[0].shape, self.x.shape)

    def test_loader_keeps_read_compatibility_with_version_1_4_contracts(self):
        destination = self.root / "legacy_1_4"
        export_dataset(self.x, self.y, self.meta, destination)
        metadata_path = destination / "metadata.csv"
        metadata = pd.read_csv(metadata_path).drop(columns=[
            "event_start_time", "event_end_time", "target_horizon_observations", "run_id", "config_version",
        ])
        metadata.to_csv(metadata_path, index=False)
        contract_path = destination / "contract.json"
        contract = json.loads(contract_path.read_text())
        contract["contract_version"] = "1.4.0"
        contract.pop("row_metadata_schema")
        contract["metadata_columns"] = list(metadata.columns)
        contract["files"]["metadata.csv"] = {
            "sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "bytes": metadata_path.stat().st_size,
        }
        contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
        manifest_path = destination / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["contract_version"] = "1.4.0"
        for relative in ("metadata.csv", "contract.json"):
            path = destination / relative
            manifest["artifacts"][relative] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
            }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

        loaded = load_dataset(destination)
        self.assertEqual(loaded[3]["contract_version"], "1.4.0")
        self.assertNotIn("target_horizon_observations", loaded[2])

    def test_new_contract_requires_valid_event_interval_and_row_run_identity(self):
        missing_interval = self.meta.drop(columns="event_start_time")
        with self.assertRaisesRegex(ValueError, "event_start_time"):
            export_dataset(self.x, self.y, missing_interval, self.root / "missing_event_interval")
        invalid_interval = self.meta.copy()
        invalid_interval["event_end_time"] = (pd.to_datetime(invalid_interval["decision_time"]) +
                                               pd.Timedelta(minutes=1)).astype(str)
        with self.assertRaisesRegex(ValueError, "event interval"):
            export_dataset(self.x, self.y, invalid_interval, self.root / "future_event_end")
        missing_run_id = self.meta.copy()
        missing_run_id.loc[0, "run_id"] = None
        with self.assertRaisesRegex(ValueError, "run_id must be one non-empty value"):
            export_dataset(self.x, self.y, missing_run_id, self.root / "missing_run_id")
        boolean_horizon = self.meta.copy()
        boolean_horizon["target_horizon_observations"] = True
        with self.assertRaisesRegex(ValueError, "target_horizon_observations must be one positive integer"):
            export_dataset(self.x, self.y, boolean_horizon, self.root / "boolean_horizon")

    def test_loader_rejects_tampered_frozen_registry_snapshot(self):
        destination = self.root / "tampered_registry_snapshot"
        export_dataset(self.x, self.y, self.meta, destination)
        contract_path = destination / "contract.json"
        contract = json.loads(contract_path.read_text())
        contract["feature_registry"]["catalog"][0]["formula"] += "; tampered"
        contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
        manifest_path = destination / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["artifacts"]["contract.json"] = {
            "sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
            "bytes": contract_path.stat().st_size,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        with self.assertRaisesRegex(ValueError, "feature registry catalog checksum mismatch"):
            load_dataset(destination)

    def test_loader_requires_manifest_to_bind_registry_version_and_catalog_hash(self):
        for field, invalid_value in (
            ("feature_registry_version", "0.0.0"),
            ("feature_registry_catalog_sha256", "0" * 64),
        ):
            with self.subTest(field=field):
                destination = self.root / f"manifest_registry_{field}"
                export_dataset(self.x, self.y, self.meta, destination)
                manifest_path = destination / "manifest.json"
                manifest = json.loads(manifest_path.read_text())
                manifest[field] = invalid_value
                manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
                with self.assertRaisesRegex(ValueError, "manifest does not bind the frozen feature registry snapshot"):
                    load_dataset(destination)

    def test_readiness_cli_reports_demo_blockers_and_nonzero_gate_status(self):
        destination = self.root / "readiness_demo"
        export_dataset(self.x, self.y, self.meta, destination)
        report = inspect_dataset_readiness(destination)
        self.assertEqual(report["research_classification"], "SYNTHETIC_TEST")
        self.assertEqual(report["validated_training_status"], "BLOCKED")
        self.assertFalse(report["validated_training_ready"])
        self.assertFalse(report["trading_ready"])
        self.assertTrue(report["blockers"])

        from quant.models.cli import main as cli_main
        output = io.StringIO()
        with patch("sys.argv", ["quant-model", "readiness", "--dataset", str(destination)]):
            with contextlib.redirect_stdout(output):
                exit_code = cli_main()
        self.assertEqual(exit_code, 2)
        cli_report = json.loads(output.getvalue())
        self.assertEqual(cli_report["validated_training_status"], "BLOCKED")
        self.assertEqual(cli_report["research_classification"], "SYNTHETIC_TEST")

    def test_validated_export_requires_all_gates(self):
        with self.assertRaises(PermissionError):
            export_dataset(self.x, self.y, self.meta, self.root / "blocked", mode="validated")
        gates = {"source_verified": True, "pit_verified": True, "untouched_holdout_verified": True}
        registered = self.x[["lag_return"]].rename(columns={"lag_return": "log_return_1"})
        with self.assertRaisesRegex(PermissionError, "requires source_pit_audit"):
            export_dataset(registered, self.y, self.meta, self.root / "boolean_bypass", mode="validated", readiness_evidence=gates)

    def test_validated_dataset_export_refuses_macro_and_cot_without_registry_admission(self):
        for feature_id in ("macro_release_value", "cot_vintage_change"):
            with self.subTest(feature_id=feature_id), self.assertRaisesRegex(
                    PermissionError, "unknown or disabled in the feature registry"):
                features = pd.DataFrame({feature_id: self.x["lag_return"]}, index=self.x.index)
                export_dataset(features, self.y, self.meta, self.root / feature_id,
                               mode="validated")

    def test_validated_feature_evidence_must_match_registered_dependency_offsets(self):
        features = self.x[["lag_return"]].rename(columns={"lag_return": "log_return_1"})
        rows = [{"status": "PIT_ELIGIBLE_FOR_REVIEW", "decision_time": stamp}
                for stamp in self.meta["decision_time"]]
        readiness = {
            "selected_features": ["log_return_1"],
            "availability_audit": {"features": {"log_return_1": {
                "dependency_row_offsets": [0], "rows": rows}}},
            "features": {"log_return_1": {
                "status": "PREDICTIVE_ELIGIBLE", "semantic_version": "1.0.0", "lineage": ["close"],
                "availability_evidence": {"non_null_row_positions": list(range(len(features)))}}},
        }
        with self.assertRaisesRegex(PermissionError, "dependency offsets do not match"):
            _validate_feature_readiness_rows(features, self.meta, readiness)

    def test_validated_export_freezes_and_rechecks_hash_linked_evidence(self):
        validated_features = self.x[["lag_return"]].rename(columns={"lag_return": "log_return_1"})
        source_audit = {
            "status": "PIT_ELIGIBLE_FOR_REVIEW",
            "source_identity": {key: {"status": "AUTHENTICATED", "evidence_reference": "fixture source evidence"} for key in
                                ("source_id", "instrument_id", "clock_timezone", "raw_time_encoding")},
            "clocks": {key: {"status": "AUTHENTICATED", "evidence_reference": "fixture clock evidence"} for key in
                       ("event_time", "bar_start", "bar_end", "bar_completed_at", "available_at")},
        }
        availability_path = self.root / "availability_review.txt"
        availability_path.write_text("reviewed availability evidence")
        row_audit = [
            {"status": "PIT_ELIGIBLE_FOR_REVIEW", "decision_time": stamp}
            for stamp in self.meta["decision_time"]
        ]
        availability_audit = {"features": {name: {"dependency_row_offsets": [-1, 0], "rows": row_audit}
                                              for name in validated_features.columns}}
        availability_audit_sha = hashlib.sha256(json.dumps(
            availability_audit, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
        feature_audit = {"status": "PREDICTIVE_ELIGIBLE", "features": {
            name: {"status": "PREDICTIVE_ELIGIBLE", "semantic_version": "1.0.0", "lineage": ["close"],
                   "availability_evidence": {"status": "AUTHENTICATED",
                                              "evidence_reference": "fixture clock review",
                                              "path": str(availability_path),
                                              "sha256": hashlib.sha256(availability_path.read_bytes()).hexdigest(),
                                              "reviewed_by": "fixture reviewer",
                                              "audit_sha256": availability_audit_sha,
                                              "non_null_rows": len(validated_features),
                                              "non_null_row_positions": list(range(len(validated_features))),
                                              "audited_rows": len(validated_features)}}
            for name in validated_features.columns},
            "selected_features": list(validated_features.columns),
            "availability_audit": availability_audit,
            "availability_audit_sha256": availability_audit_sha}
        source_evidence_path = self.root / "signed_source_evidence.txt"
        source_evidence_path.write_text("synthetic test evidence fixture; never use as production evidence")
        source_evidence_hash = hashlib.sha256(source_evidence_path.read_bytes()).hexdigest()
        source_claims = {
            name: sign_evidence_claim(EvidenceClaim(
                "INDEPENDENT_AUDIT", str(source_evidence_path), source_evidence_hash,
                value=("fixture" if name == "source_id" else "SYNTHETIC" if name == "instrument_id" else f"fixture {name}"),
                reviewed_by="dataset-model test", issuer="test fixture", retrieved_at="2024-01-02T00:00:00Z",
                evidence_type="TEST_FIXTURE", validity_start="2020-01-01T00:00:00Z",
                validity_end="2030-01-01T00:00:00Z", coverage_start="2024-01-01T00:00:00Z",
                coverage_end="2025-01-01T00:00:00Z", confidence=1.0),
                reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET)
            for name in ("source_id", "instrument_id", "clock_semantics", "session_calendar", "revision_policy", "rights")
        }
        reviewer_keys_path = self.root / "trusted_test_reviewers.json"
        reviewer_keys_path.write_text(json.dumps({"reviewers": {TEST_REVIEWER_KEY_ID: TEST_REVIEWER_SECRET}}))
        with patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(reviewer_keys_path)}):
            protocol = create_precommit_protocol(
                development_cutoff="2024-01-01T00:00:00Z", precommitted_at="2024-01-02T00:00:00Z",
                source_id="fixture", instrument_id="SYNTHETIC", horizons=[1],
                development_input_sha256="a" * 64, code_sha256="b" * 64,
                feature_catalog_sha256="c" * 64, scoring_config_sha256="d" * 64,
                source_identity_status="VERIFIED", source_identity_evidence_sha256=source_evidence_hash,
                source_identity_evidence_ref=str(source_evidence_path), source_evidence_claims=source_claims,
                untouched_governance_status="PRECOMMITTED_AND_SEALED")
        evidence = {}
        for name, value in (("source_pit_audit", source_audit), ("feature_readiness", feature_audit),
                            ("holdout_protocol", protocol)):
            path = self.root / f"{name}.json"
            path.write_text(json.dumps(value))
            evidence[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        destination = self.root / "eligible"
        with patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(reviewer_keys_path)}):
            contract = export_dataset(validated_features, self.y, self.meta, destination, mode="validated", readiness_evidence=evidence)
        self.assertEqual(contract["status"], "VERIFIED_PIT_TRAINABLE")
        with patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(reviewer_keys_path)}):
            self.assertTrue(inspect_dataset_readiness(destination)["validated_training_ready"])
        with patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(reviewer_keys_path)}):
            loaded = load_dataset(destination, mode="validated")
        self.assertEqual(loaded[3]["status"], "VERIFIED_PIT_TRAINABLE")
        availability_path.unlink()
        with patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(reviewer_keys_path)}):
            self.assertTrue(inspect_dataset_readiness(destination)["validated_training_ready"])
        copied_feature_audit_path = destination / contract["readiness_evidence"]["feature_readiness"]["path"]
        copied_feature_audit = json.loads(copied_feature_audit_path.read_text())
        copied_availability_path = destination / copied_feature_audit["features"]["log_return_1"]["availability_evidence"]["path"]
        copied_availability_path.write_text("tampered frozen evidence")
        with patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(reviewer_keys_path)}):
            with self.assertRaises((PermissionError, ValueError)):
                inspect_dataset_readiness(destination)
        # Restore the nested evidence so the separate feature-audit tamper check is isolated.
        copied_availability_path.write_text("reviewed availability evidence")
        evidence_path = destination / contract["readiness_evidence"]["feature_readiness"]["path"]
        evidence_path.write_text("{}")
        with patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(reviewer_keys_path)}):
            with self.assertRaises((PermissionError, ValueError)):
                load_dataset(destination, mode="validated")

    def test_ridge_training_is_chronological_and_labeled(self):
        dataset = self.root / "dataset"
        export_dataset(self.x, self.y, self.meta, dataset)
        output = self.root / "trained"
        card = train_baseline(dataset, output, model="ridge")
        self.assertEqual(card["status"], "RESEARCH_SANDBOX")
        self.assertEqual(card["warning"], "NOT VALIDATED / NOT FOR TRADING")
        self.assertEqual(card["metrics"]["rows_train"], 24)
        self.assertEqual(card["metrics"]["rows_evaluation"], 6)
        self.assertTrue((output / "predictions.csv").is_file())
        self.assertTrue((output / "model_artifact.json").is_file())
        split = json.loads((output / "split_definitions.json").read_text())
        self.assertEqual(split["schema_version"], "1.0.0")
        self.assertEqual(split["final_development_split"]["train_row_indices"], list(range(24)))
        self.assertEqual(split["final_development_split"]["purged_row_indices"], [])
        self.assertEqual(split["final_development_split"]["evaluation_row_indices"], list(range(24, 30)))
        self.assertEqual(card["split_definition"]["sha256"],
                         hashlib.sha256((output / "split_definitions.json").read_bytes()).hexdigest())
        saved_predictions = predict_with_artifact(output / "model_artifact.json", self.x.iloc[24:])
        recorded_predictions = pd.read_csv(output / "predictions.csv")["predicted"].to_numpy()
        np.testing.assert_allclose(saved_predictions, recorded_predictions, rtol=0, atol=1e-15)
        with self.assertRaisesRegex(ValueError, "columns and order"):
            predict_with_artifact(output / "model_artifact.json", self.x.iloc[24:][["volatility", "lag_return"]])
        with self.assertRaisesRegex(ValueError, "requires the log_return_1 feature"):
            train_baseline(dataset, self.root / "missing_persistence_feature", model="persistence")
        self.assertEqual(json.loads((output / "model_card.json").read_text())["feature_columns"], list(self.x.columns))
        self.assertIsNone(card["metrics"]["spearman_ic_block_bootstrap_95pct"])
        self.assertIsNone(card["metrics"]["mae_moving_block_bootstrap_95pct"])
        self.assertIsNone(card["metrics"]["rmse_moving_block_bootstrap_95pct"])
        self.assertEqual(card["walk_forward_evaluation"]["status"], "COMPLETED")
        self.assertEqual(len(card["walk_forward_evaluation"]["folds"]), 3)
        self.assertTrue((output / "walk_forward_predictions.csv").is_file())
        portfolio = card["illustrative_portfolio"]
        self.assertEqual(portfolio["status"], "ILLUSTRATIVE_ONLY_NOT_A_BACKTEST")
        scenarios = portfolio["scenarios"]
        self.assertGreater(scenarios[0]["total_unit_notional_turnover"], 0)
        self.assertGreater(scenarios[0]["net_cumulative_log_return"], scenarios[-1]["net_cumulative_log_return"])
        self.assertTrue((output / "illustrative_portfolio.json").is_file())
        portfolio_rows = pd.read_csv(output / "illustrative_portfolio.csv")
        self.assertEqual(len(portfolio_rows), card["metrics"]["rows_evaluation"])
        self.assertEqual(portfolio_rows["dataset_row_index"].tolist(), list(range(24, 30)))
        self.assertTrue(pd.to_datetime(portfolio_rows["decision_time"], utc=True).equals(
            pd.to_datetime(self.meta["decision_time"].iloc[24:30], utc=True).reset_index(drop=True)))
        self.assertTrue({"position", "unit_notional_turnover", "gross_strategy_log_return",
                         "net_log_return_fee_0bps"}.issubset(portfolio_rows.columns))

    def test_persistence_baseline_replays_only_the_latest_return_feature(self):
        dataset = self.root / "persistence_dataset"
        features = self.x.rename(columns={"lag_return": "log_return_1"})
        export_dataset(features, self.y, self.meta, dataset)
        output = self.root / "persistence_model"
        card = train_baseline(dataset, output, model="persistence")
        self.assertEqual(card["persistence_feature"], "log_return_1")
        predictions = pd.read_csv(output / "predictions.csv")["predicted"].to_numpy()
        np.testing.assert_allclose(predictions, features["log_return_1"].iloc[24:].to_numpy())
        artifact_predictions = predict_with_artifact(output / "model_artifact.json", features.iloc[24:])
        np.testing.assert_allclose(artifact_predictions, predictions)

    def test_illustrative_portfolio_skips_overlapping_target_intervals(self):
        decisions = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
        report = _illustrative_portfolio_scenarios(
            np.ones(4), np.array([0.1, 0.2, 0.3, 0.4]),
            decision_times=decisions,
            target_end_times=decisions + pd.Timedelta(days=2),
            fee_bps_grid=(0.0, 10.0), slippage_bps=5.0,
        )
        self.assertEqual(report["status"], "ILLUSTRATIVE_ONLY_NOT_A_BACKTEST")
        self.assertEqual([trade["evaluation_row"] for trade in report["trades"]], [0, 2])
        self.assertEqual([row["trade_accepted"] for row in report["observations"]], [True, False, True, False])
        self.assertEqual(report["scenarios"][0]["trade_count"], 2)
        self.assertEqual(report["scenarios"][0]["skipped_overlapping_signals"], 2)
        self.assertEqual(report["scenarios"][0]["total_unit_notional_turnover"], 2.0)
        self.assertAlmostEqual(report["scenarios"][0]["net_cumulative_log_return"], 0.399)
        self.assertAlmostEqual(report["scenarios"][1]["net_cumulative_log_return"], 0.397)
        self.assertAlmostEqual(sum(row["net_log_return_fee_10bps"] for row in report["observations"]), 0.397)

    def test_elastic_net_baseline_runs_with_training_only_scaling(self):
        dataset = self.root / "elastic_dataset"
        export_dataset(self.x, self.y, self.meta, dataset)
        card = train_baseline(dataset, self.root / "elastic_trained", model="elastic_net",
                              alpha=0.01, l1_ratio=0.7)
        self.assertEqual(card["model"], "elastic_net")
        self.assertEqual(card["l1_ratio"], 0.7)
        self.assertEqual(card["preprocessing"],
                         "training-fold median imputation and standardization fit on chronological training rows only")
        self.assertTrue(np.isfinite(card["coefficients_standardized"]).all())

    def test_nested_ridge_selection_is_chronological_and_final_segment_is_excluded(self):
        first_dataset = self.root / "nested_dataset"
        export_dataset(self.x, self.y, self.meta, first_dataset)
        first = train_baseline(first_dataset, self.root / "nested_model", model="ridge",
                               alpha_grid=[0.01, 0.1, 10.0])
        selection = first["parameter_selection"]
        self.assertEqual(selection["method"], "nested_expanding_walk_forward_rmse")
        self.assertEqual(len(selection["outer_folds"]), 3)
        outer_splits = first["walk_forward_evaluation"]["folds"]
        first_evaluation_time = pd.to_datetime(self.meta["decision_time"].iloc[24], utc=True)
        for selected, outer in zip(selection["outer_folds"], outer_splits):
            self.assertEqual(selected["method"], "nested_expanding_walk_forward_rmse")
            self.assertLess(pd.Timestamp(outer["validation_end"]), first_evaluation_time)
            for trial in selected["trials"]:
                for inner in trial["folds"]:
                    self.assertLess(pd.Timestamp(inner["validation_end"]), pd.Timestamp(outer["validation_start"]))
        final_selection = selection["final_development_selection"]
        self.assertEqual(len(final_selection["trials"]), 3)
        split = json.loads((self.root / "nested_model" / "split_definitions.json").read_text())
        self.assertEqual(len(split["nested_parameter_selection"]["final_development_training"]), 3)
        self.assertEqual(len(split["outer_walk_forward_splits"]), 3)
        for fold in split["nested_parameter_selection"]["final_development_training"]:
            self.assertFalse(set(fold["train_row_indices"]) & set(fold["validation_row_indices"]))
            boundary = min(fold["validation_row_indices"])
            self.assertTrue(all(pd.Timestamp(self.meta["label_available_at"].iloc[index]) <
                                pd.Timestamp(self.meta["decision_time"].iloc[boundary])
                                for index in fold["train_row_indices"]))
        for trial in final_selection["trials"]:
            self.assertEqual(len(trial["folds"]), 3)
            for fold in trial["folds"]:
                self.assertLess(pd.Timestamp(fold["validation_end"]), first_evaluation_time)
        self.assertTrue((self.root / "nested_model" / "parameter_selection.json").is_file())

        changed_x = self.x.copy()
        changed_y = self.y.copy()
        changed_x.iloc[24:] *= 1000
        changed_y.iloc[24:] += 100
        second_dataset = self.root / "nested_dataset_future_changed"
        export_dataset(changed_x, changed_y, self.meta, second_dataset)
        second = train_baseline(second_dataset, self.root / "nested_model_future_changed", model="ridge",
                                alpha_grid=[0.01, 0.1, 10.0])
        self.assertEqual(final_selection, second["parameter_selection"]["final_development_selection"])
        self.assertEqual(first["imputation_values"], second["imputation_values"])

    def test_nested_elastic_net_selects_alpha_and_l1_ratio(self):
        dataset = self.root / "nested_elastic_dataset"
        export_dataset(self.x, self.y, self.meta, dataset)
        card = train_baseline(dataset, self.root / "nested_elastic_model", model="elastic_net",
                              alpha_grid=[0.001, 0.1], l1_ratio_grid=[0.25, 0.75])
        final = card["parameter_selection"]["final_development_selection"]
        self.assertEqual(len(final["trials"]), 4)
        self.assertEqual(card["selected_alpha"], final["selected"]["alpha"])
        self.assertEqual(card["l1_ratio"], final["selected"]["l1_ratio"])

    def test_nested_parameter_grids_reject_duplicate_candidates(self):
        dataset = self.root / "duplicate_grid_dataset"
        export_dataset(self.x, self.y, self.meta, dataset)
        with self.assertRaisesRegex(ValueError, "duplicates"):
            train_baseline(dataset, self.root / "duplicate_grid_model", alpha_grid=[0.1, 0.1])

    def test_validated_mode_refuses_demo_dataset(self):
        dataset = self.root / "dataset"
        export_dataset(self.x, self.y, self.meta, dataset)
        with self.assertRaises(PermissionError):
            train_baseline(dataset, self.root / "trained", mode="validated")

    def test_engineering_demo_mode_alone_cannot_classify_real_market_metadata_as_synthetic(self):
        market_metadata = self.meta.copy()
        market_metadata["source_id"] = "tradingview"
        market_metadata["instrument_id"] = "XAUUSD"
        with self.assertRaisesRegex(ValueError, "SYNTHETIC_TEST requires explicit synthetic source lineage"):
            export_dataset(self.x, self.y, market_metadata, self.root / "false_synthetic")

    def test_loader_keeps_read_compatibility_with_version_1_5_contracts(self):
        destination = self.root / "legacy_1_5"
        export_dataset(self.x, self.y, self.meta, destination)
        contract_path = destination / "contract.json"
        contract = json.loads(contract_path.read_text())
        contract["contract_version"] = "1.5.0"
        contract.pop("research_classification")
        contract["readiness"].pop("research_classification", None)
        contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
        readiness_path = destination / "readiness.json"
        readiness = json.loads(readiness_path.read_text())
        readiness.pop("research_classification", None)
        readiness_path.write_text(json.dumps(readiness, indent=2, sort_keys=True) + "\n")
        manifest_path = destination / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["contract_version"] = "1.5.0"
        manifest.pop("research_classification", None)
        for relative in ("contract.json", "readiness.json"):
            path = destination / relative
            manifest["artifacts"][relative] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
            }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

        loaded = load_dataset(destination)
        self.assertEqual(loaded[3]["contract_version"], "1.5.0")
        self.assertNotIn("research_classification", loaded[3])

    def test_unverified_real_classification_cannot_be_upgraded_in_contract(self):
        from quant.eda.exploratory import build_exploratory_xauusd_dataset

        real_input = self.root / "real_style.csv"
        dates = pd.date_range("2024-01-01", periods=90, freq="D")
        pd.DataFrame({"trade_date": dates.strftime("%Y-%m-%d"), "symbol": "XAUUSD",
                      "close": np.linspace(1900.0, 2000.0, len(dates)),
                      "source": "tradingview"}).to_csv(real_input, index=False)
        dataset = self.root / "unverified_real"
        build_exploratory_xauusd_dataset(real_input, dataset)
        contract_path = dataset / "contract.json"
        contract = json.loads(contract_path.read_text())
        contract["research_classification"] = "VERIFIED_PIT"
        contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
        manifest_path = dataset / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["artifacts"]["contract.json"] = {
            "sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
            "bytes": contract_path.stat().st_size,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        with self.assertRaisesRegex(ValueError, "research classification"):
            load_dataset(dataset, mode="exploratory_unverified")

    def test_validated_training_cli_reports_machine_readable_blocker(self):
        dataset = self.root / "dataset"
        export_dataset(self.x, self.y, self.meta, dataset)
        from quant.models.cli import main as cli_main
        output = io.StringIO()
        with patch("sys.argv", ["quant-model", "train", "--dataset", str(dataset),
                                 "--output", str(self.root / "blocked_model"), "--mode", "validated"]), \
                contextlib.redirect_stdout(output):
            exit_code = cli_main()
        report = json.loads(output.getvalue())
        self.assertEqual(exit_code, 2)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual(report["mode"], "validated")
        self.assertFalse(report["validated_training_ready"])
        self.assertFalse(report["trading_ready"])
        self.assertTrue(report["blockers"])
        self.assertFalse((self.root / "blocked_model").exists())

    def test_training_purges_labels_that_overlap_validation_boundary(self):
        dataset = self.root / "dataset"
        metadata = self.meta.copy()
        metadata["target_end_time"] = (pd.to_datetime(metadata["decision_time"], utc=True) + pd.Timedelta(days=2)).astype(str)
        metadata["label_available_at"] = (pd.to_datetime(metadata["target_end_time"], utc=True) + pd.Timedelta(minutes=1)).astype(str)
        export_dataset(self.x, self.y, metadata, dataset)
        card = train_baseline(dataset, self.root / "trained", model="zero")
        self.assertEqual(card["metrics"]["rows_purged_for_label_overlap"], 2)
        self.assertEqual(card["metrics"]["rows_train"], 22)
        self.assertIsNone(card["metrics"]["directional_accuracy"])
        self.assertTrue(all(fold["purged_rows"] > 0 for fold in card["walk_forward_evaluation"]["folds"]))

    def test_training_purges_until_label_is_available_not_only_target_end(self):
        dataset = self.root / "late_label_dataset"
        metadata = self.meta.copy()
        metadata["target_end_time"] = (pd.to_datetime(metadata["decision_time"], utc=True) + pd.Timedelta(hours=12)).astype(str)
        metadata["label_available_at"] = (pd.to_datetime(metadata["decision_time"], utc=True) + pd.Timedelta(days=2)).astype(str)
        export_dataset(self.x, self.y, metadata, dataset)
        card = train_baseline(dataset, self.root / "late_label_trained", model="zero")
        self.assertEqual(card["metrics"]["rows_purged_for_label_overlap"], 2)

    def test_export_rejects_future_feature_and_early_label_availability(self):
        future_feature = self.meta.copy()
        future_feature.loc[0, "feature_available_at"] = "2024-01-02T00:00:00Z"
        with self.assertRaisesRegex(ValueError, "feature_available_at"):
            export_dataset(self.x, self.y, future_feature, self.root / "future_feature")

        early_label = self.meta.copy()
        early_label.loc[0, "label_available_at"] = "2024-01-01T01:00:00Z"
        with self.assertRaisesRegex(ValueError, "label_available_at"):
            export_dataset(self.x, self.y, early_label, self.root / "early_label")

    def test_export_requires_source_and_explicit_timezone_aware_clocks(self):
        missing_source = self.meta.drop(columns=["source_id"])
        with self.assertRaisesRegex(ValueError, "source_id"):
            export_dataset(self.x, self.y, missing_source, self.root / "missing_source")

        naive_clock = self.meta.copy()
        naive_clock.loc[0, "decision_time"] = "2024-01-01 00:00:00"
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            export_dataset(self.x, self.y, naive_clock, self.root / "naive_clock")

    def test_rank_ic_bootstrap_interval_is_deterministic_for_sufficient_rows(self):
        actual = np.linspace(-1, 1, 40)
        prediction = actual + np.sin(np.arange(40)) * 0.1
        first = _block_bootstrap_spearman_interval(prediction, actual)
        second = _block_bootstrap_spearman_interval(prediction, actual)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        self.assertLessEqual(first[0], first[1])
        intervals = _block_bootstrap_metric_intervals(prediction, actual)
        self.assertEqual(set(intervals), {"mae", "rmse", "directional_accuracy", "spearman_ic"})
        for interval in intervals.values():
            self.assertEqual(len(interval), 2)
            self.assertLessEqual(interval[0], interval[1])
        self.assertEqual(intervals, _block_bootstrap_metric_intervals(prediction, actual))
        self.assertEqual(_maximum_target_overlap_span(
            pd.date_range("2024-01-01", periods=40, tz="UTC"),
            pd.date_range("2024-01-01", periods=40, tz="UTC") + pd.Timedelta(days=5),
            start_index=0), 5)
        no_independent_blocks = _block_bootstrap_metric_intervals(
            prediction, actual, minimum_block_length=len(actual))
        self.assertTrue(all(interval is None for interval in no_independent_blocks.values()))

    def test_bootstrap_block_length_sensitivity_is_deterministic_and_respects_overlap_floor(self):
        actual = np.sin(np.arange(120) / 7)
        prediction = actual * 0.4 + np.cos(np.arange(120) / 5) * 0.2
        first = _block_bootstrap_block_length_sensitivity(
            prediction, actual, replicates=80, minimum_block_length=5)
        second = _block_bootstrap_block_length_sensitivity(
            prediction, actual, replicates=80, minimum_block_length=5)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "illustrative_sensitivity")
        lengths = [item["block_length_observations"] for item in first["scenarios"]]
        self.assertEqual(lengths, sorted(set(lengths)))
        self.assertTrue(all(length >= 5 for length in lengths))
        self.assertTrue(all(len(item["intervals_95pct"]["mae"]) == 2
                            for item in first["scenarios"]))
        with self.assertRaisesRegex(ValueError, "target-overlap minimum"):
            _block_bootstrap_metric_intervals(
                prediction, actual, minimum_block_length=5, block_length=4)

    def test_regime_threshold_is_fit_on_training_rows_and_validation_is_partitioned(self):
        train_state = np.arange(1.0, 101.0)
        validation_state = np.array([20.0, 40.0, 80.0, 100.0])
        actual = np.array([.01, -.01, .02, -.02])
        prediction = actual * .5
        baseline = np.zeros(4)
        first = _fold_local_regime_metrics(
            train_state, validation_state, actual, prediction, baseline,
            feature_name="volatility_20")
        changed = _fold_local_regime_metrics(
            train_state, np.array([1e9, 1e9, 1e9, 1e9]), actual, prediction, baseline,
            feature_name="volatility_20")
        self.assertEqual(first["status"], "completed")
        self.assertEqual(first["threshold_value_from_training_only"], 75.25)
        self.assertEqual(first["threshold_value_from_training_only"],
                         changed["threshold_value_from_training_only"])
        self.assertEqual(first["states"]["low_or_normal"]["validation_rows"], 2)
        self.assertEqual(first["states"]["high_volatility"]["validation_rows"], 2)
        self.assertEqual(sum(state["validation_rows"] for state in first["states"].values()), 4)

    def test_hac_mse_sensitivity_reports_predeclared_lags_and_insufficient_sample(self):
        values = np.sin(np.arange(120) / 8) + .1 * np.cos(np.arange(120) / 3)
        result = _hac_mse_improvement_sensitivity(values, target_overlap_span=5)
        self.assertEqual(result["status"], "illustrative_hac_sensitivity")
        self.assertEqual([item["hac_max_lag_observations"] for item in result["scenarios"]],
                         [0, 4, 5, 11])
        self.assertTrue(all(len(item["normal_approximation_95pct_interval"]) == 2
                            for item in result["scenarios"]))
        self.assertGreaterEqual(result["scenarios"][-1]["normal_approximation_95pct_interval"][1],
                                result["scenarios"][-1]["normal_approximation_95pct_interval"][0])
        self.assertEqual(_hac_mse_improvement_sensitivity(
            values[:20], target_overlap_span=5)["status"], "insufficient_rows")


if __name__ == "__main__":
    unittest.main()
