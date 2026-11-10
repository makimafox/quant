from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from quant.eda.features import build_feature_readiness


class FeatureReadinessTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.features = pd.DataFrame({"log_return_1": [float("nan"), 0.01, -0.02]})
        self.source_rows = pd.DataFrame({"close": [100.0, 101.0, 99.0]})
        self.decision_times = pd.Series(pd.date_range("2025-01-01", periods=3, tz="UTC"))
        self.source_audit = {
            "status": "PIT_ELIGIBLE_FOR_REVIEW",
            "source_identity": {
                name: {"status": "AUTHENTICATED", "evidence_reference": f"review:{name}"}
                for name in ("source_id", "instrument_id", "clock_timezone", "raw_time_encoding")
            },
            "clocks": {
                name: {"status": "AUTHENTICATED", "evidence_reference": f"review:{name}"}
                for name in ("event_time", "bar_start", "bar_end", "bar_completed_at", "available_at")
            },
        }
        self.availability_audit = {
            "status": "PIT_ELIGIBLE_FOR_REVIEW",
            "features": {"log_return_1": {"dependency_row_offsets": [-1, 0], "rows": [
                {"status": "BLOCKED", "decision_time": "2025-01-01T00:00:00Z"},
                {"status": "PIT_ELIGIBLE_FOR_REVIEW", "decision_time": "2025-01-02T00:00:00Z"},
                {"status": "PIT_ELIGIBLE_FOR_REVIEW", "decision_time": "2025-01-03T00:00:00Z"},
            ]}},
        }
        self.evidence_path = self.root / "review.json"
        self.evidence_path.write_text('{"review":"approved for timing review"}')
        self.evidence = {"log_return_1": {
            "path": str(self.evidence_path),
            "reference": "independent-review:case-42",
            "sha256": hashlib.sha256(self.evidence_path.read_bytes()).hexdigest(),
            "reviewed_by": "reviewer-1",
        }}

    def build(self, **overrides):
        args = {
            "selected_features": ["log_return_1"],
            "source_rows": self.source_rows,
            "decision_times": self.decision_times,
            "source_audit": self.source_audit,
            "availability_audit": self.availability_audit,
            "availability_evidence": self.evidence,
        }
        args.update(overrides)
        return build_feature_readiness(self.features, **args)

    def test_eligible_status_requires_aligned_passing_non_null_rows_and_review_evidence(self):
        result = self.build()
        feature = result["features"]["log_return_1"]
        self.assertEqual(result["status"], "PREDICTIVE_ELIGIBLE")
        self.assertEqual(feature["status"], "PREDICTIVE_ELIGIBLE")
        self.assertEqual(feature["availability_evidence"]["non_null_rows"], 2)
        self.assertEqual(feature["availability_evidence"]["reviewed_by"], "reviewer-1")
        self.assertFalse(result["trading_ready"])

    def test_disabled_or_unknown_registry_features_fail_closed(self):
        disabled = self.build(selected_features=["range_ratio"])
        self.assertEqual(disabled["status"], "BLOCKED")
        self.assertIn("registry disables", " ".join(disabled["features"]["range_ratio"]["blockers"]))
        unknown = self.build(selected_features=["invented_feature"])
        self.assertEqual(unknown["status"], "BLOCKED")
        recursive = self.build(selected_features=["ema_gap_20"])
        self.assertIn("registry disables", " ".join(recursive["features"]["ema_gap_20"]["blockers"]))
        for feature_id in ("macro_release_value", "cot_vintage_change"):
            result = self.build(selected_features=[feature_id])
            self.assertEqual(result["status"], "BLOCKED")
            self.assertIn("registry disables", " ".join(result["features"][feature_id]["blockers"]))

    def test_row_source_and_evidence_failures_block_feature_readiness(self):
        late_rows = {"status": "PIT_ELIGIBLE_FOR_REVIEW", "features": {"log_return_1": {
            "dependency_row_offsets": [-1, 0], "rows": [
            {"status": "BLOCKED", "decision_time": "2025-01-01T00:00:00Z"},
            {"status": "BLOCKED", "decision_time": "2025-01-02T00:00:00Z"},
            {"status": "PIT_ELIGIBLE_FOR_REVIEW", "decision_time": "2025-01-03T00:00:00Z"}
        ]}}}
        self.assertEqual(self.build(availability_audit=late_rows)["status"], "BLOCKED")
        self.assertEqual(self.build(source_audit={"status": "BLOCKED"})["status"], "BLOCKED")
        self.evidence_path.write_text("tampered")
        self.assertEqual(self.build()["status"], "BLOCKED")

    def test_misaligned_decision_times_block_readiness(self):
        misaligned = self.decision_times.copy()
        misaligned.iloc[2] += pd.Timedelta(days=1)
        result = self.build(decision_times=misaligned)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertIn("misaligned", " ".join(result["features"]["log_return_1"]["blockers"]))


if __name__ == "__main__":
    unittest.main()
