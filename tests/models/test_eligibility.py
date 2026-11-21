"""Authorization-gate tests use metadata only; no market observations are created."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quant.models.eligibility import EligibilityError, require_dataset_authorization
from quant.models.feature_importance import run_research as run_feature_importance_research
from quant.models.pipeline import run_gold_model_pipeline
from quant.models.research_pipeline import run_gold_research
from quant.models.unified_research_pipeline import run_unified_research


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BLOCKER = PROJECT_ROOT / "research/quant/phase88/execution_status.json"
OPERATIONS = [
    "target_construction",
    "model_training",
    "model_evaluation",
    "model_selection",
    "forecast_calibration",
    "backtesting",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DatasetEligibilityTests(unittest.TestCase):
    def test_missing_authorization_fails_without_inspecting_dataset(self) -> None:
        with self.assertRaisesRegex(EligibilityError, "no source-specific authorization"):
            require_dataset_authorization("/not/a/real/dataset", None)

    def test_research_runner_checks_gate_before_dataset_loader(self) -> None:
        with patch("quant.models.research_pipeline.load_dataset") as load_dataset:
            with self.assertRaises(EligibilityError):
                run_gold_research("/not/a/real/dataset", "/tmp/no-output", bootstrap_replicates=100,
                                  authorization_record=None)
        load_dataset.assert_not_called()

    def test_legacy_model_runner_checks_gate_before_dataset_loader(self) -> None:
        with patch("quant.models.pipeline.load_dataset") as load_dataset:
            with self.assertRaises(EligibilityError):
                run_gold_model_pipeline("/not/a/real/dataset", "/tmp/no-model-output",
                                        authorization_record=None)
        load_dataset.assert_not_called()

    def test_stable_feature_selection_checks_gate_before_dataset_loader(self) -> None:
        with patch("quant.models.feature_importance.load_dataset") as load_dataset:
            with self.assertRaises(EligibilityError):
                run_feature_importance_research(
                    Path("/not/a/real/dataset"), Path("/not/a/correlation/run"),
                    Path("/tmp/no-feature-output"), authorization_record=None,
                )
        load_dataset.assert_not_called()

    def test_unified_runner_checks_gate_before_dataset_loader_or_output_creation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"
            with patch("quant.models.unified_research_pipeline._canonical_inputs") as load_dataset:
                with self.assertRaises(EligibilityError):
                    run_unified_research(
                        "/not/a/real/dataset", output, authorization_record=None,
                        include_autogluon=False,
                    )
            load_dataset.assert_not_called()
            self.assertFalse(output.exists())

    def test_current_restricted_decision_is_not_an_authorization(self) -> None:
        with self.assertRaisesRegex(EligibilityError, "decision must be ELIGIBLE"):
            require_dataset_authorization(
                "/not/a/real/dataset", BLOCKER,
            )

    def test_independent_source_review_is_required(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            record_path = Path(temporary) / "authorization.json"
            record_path.write_text(json.dumps({
                "decision": "ELIGIBLE",
                "authorization_id": "review-1",
                "review_type": "OWNER_ATTESTATION",
            }), encoding="utf-8")
            with patch("quant.models.eligibility._AUTHORIZATION_ROOT", Path(temporary)):
                with self.assertRaisesRegex(EligibilityError, "independent, source-specific"):
                    require_dataset_authorization("/not/a/real/dataset", record_path)

    def test_scope_gap_fails_before_dataset_manifest_access(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            record_path = Path(temporary) / "authorization.json"
            record_path.write_text(json.dumps({
                "decision": "ELIGIBLE",
                "authorization_id": "review-2",
                "review_type": "INDEPENDENT_SOURCE_SPECIFIC_REVIEW",
                "reviewer": {"role": "AUTHORIZED_INDEPENDENT_REVIEWER"},
                "reviewed_at_utc": "2026-11-19T14:00:00Z",
                "supersedes_decision": {
                    "path": "research/quant/phase88/execution_status.json",
                    "sha256": digest(BLOCKER),
                },
                "dataset": {"dataset_id": "test", "source_ids": ["one"],
                            "path": "/not/a/real/dataset"},
                "authorized_operations": ["target_construction"],
            }), encoding="utf-8")
            with patch("quant.models.eligibility._AUTHORIZATION_ROOT", Path(temporary)):
                with self.assertRaisesRegex(EligibilityError, "does not cover required operations"):
                    require_dataset_authorization("/not/a/real/dataset", record_path)

    def test_matching_reviewed_metadata_and_evidence_are_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            # This fixture is authorization/manifest metadata only; it contains
            # no observations, targets, or synthetic market data.
            (dataset / "manifest.json").write_text('{"snapshot":"reviewed"}\n', encoding="utf-8")
            rights = root / "source-license.txt"
            rights.write_text("reviewed source-specific permission evidence\n", encoding="utf-8")
            record_path = root / "authorization.json"
            record = {
                "decision": "ELIGIBLE",
                "review_type": "INDEPENDENT_SOURCE_SPECIFIC_REVIEW",
                "authorization_id": "review-3",
                "reviewer": {"role": "AUTHORIZED_INDEPENDENT_REVIEWER"},
                "reviewed_at_utc": "2026-11-19T14:00:00Z",
                "supersedes_decision": {
                    "path": "research/quant/phase88/execution_status.json",
                    "sha256": digest(BLOCKER),
                },
                "dataset": {
                    "dataset_id": "reviewed-xau-dataset",
                    "source_ids": ["reviewed-source"],
                    "path": str(dataset),
                    "manifest_sha256": digest(dataset / "manifest.json"),
                },
                "authorized_operations": OPERATIONS,
                "sources": [{
                    "source_id": "reviewed-source",
                    "provider": "reviewed-provider",
                    "dataset_id": "reviewed-xau-dataset",
                    "status": "AUTHORIZED",
                    "review_status": "APPROVED",
                    "authority": "Reviewed source rights holder",
                    "authority_type": "SOURCE_RIGHTS_HOLDER",
                    "reviewed_by": "Independent reviewer",
                    "authorization_owner": "Dataset owner",
                    "reviewed_at_utc": "2026-11-19T14:00:00Z",
                    "authorized_operations": OPERATIONS,
                    "evidence_files": [{
                        "path": str(rights),
                        "sha256": digest(rights),
                        "evidence_type": "WRITTEN_SOURCE_PERMISSION",
                    }],
                }],
            }
            record_path.write_text(json.dumps(record), encoding="utf-8")

            with patch("quant.models.eligibility._AUTHORIZATION_ROOT", root):
                result = require_dataset_authorization(dataset, record_path)

        self.assertEqual(result["authorization_id"], "review-3")
        self.assertEqual(result["sources"], ["reviewed-source"])
        self.assertEqual(result["authorized_operations"], sorted(OPERATIONS))


if __name__ == "__main__":
    unittest.main()
