import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from quant.eda.phase13_run import run_audit


REPO = Path(__file__).resolve().parents[2]
FIXED_TIME = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)


class Phase13AuditRunTests(unittest.TestCase):
    def test_audit_is_deterministic_and_manifest_hashes_every_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = run_audit(REPO, root / "first", now=FIXED_TIME)
            second = run_audit(REPO, root / "second", now=FIXED_TIME)

            expected = {"source_capability.json", "availability_matrix.json", "missing_evidence.json",
                        "evidence_contract.json", "research_basis.json", "pit_audit.json",
                        "source_reconciliation.json", "quarantine_status.json", "audit_summary.json",
                        "plots/source_availability_matrix.png"}
            for name in expected:
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())

            manifest = json.loads((first / "manifest.json").read_text())
            expected_manifest_hash = manifest.pop("manifest_sha256")
            self.assertEqual(hashlib.sha256((json.dumps(manifest, sort_keys=True, indent=2,
                                                         ensure_ascii=False, allow_nan=False, default=str) + "\n").encode()).hexdigest(),
                             expected_manifest_hash)
            self.assertEqual(set(manifest["artifacts"]), expected)
            for name, entry in manifest["artifacts"].items():
                payload = (first / name).read_bytes()
                self.assertEqual(len(payload), entry["bytes"])
                self.assertEqual(hashlib.sha256(payload).hexdigest(), entry["sha256"])

    def test_source_labels_and_manual_status_do_not_upgrade_readiness(self):
        with tempfile.TemporaryDirectory() as temp:
            run = run_audit(REPO, Path(temp), now=FIXED_TIME)
            capability = json.loads((run / "source_capability.json").read_text())
            missing = json.loads((run / "missing_evidence.json").read_text())
            summary = json.loads((run / "audit_summary.json").read_text())
            self.assertEqual(capability["classification"], "UNVERIFIED_EXPLORATORY_REAL")
            self.assertEqual(capability["strict_pit_status"], "PIT_BLOCKED")
            self.assertFalse(capability["strict_pit_override_available"])
            self.assertEqual(missing["overall_status"], "BLOCKED")
            self.assertEqual(summary["verified_pit_data"], "NO_GO")
            self.assertFalse(summary["model_scoring_performed"])
            self.assertFalse(summary["holdout_labels_read_or_scored"])
            self.assertTrue(missing["missing_evidence"])
            reconciliation = json.loads((run / "source_reconciliation.json").read_text())
            self.assertEqual(reconciliation["eligible_pair_count"], 0)
            self.assertEqual(reconciliation["price_comparison_count"], 0)
            self.assertTrue(all(pair["status"] == "BLOCKED_NOT_COMPARABLE"
                                for pair in reconciliation["pairs"]))
            evidence_contract = json.loads((run / "evidence_contract.json").read_text())
            self.assertIn("reviewer_key_id", evidence_contract["required_fields"])
            self.assertIn("review_signature", evidence_contract["required_fields"])


if __name__ == "__main__":
    unittest.main()
