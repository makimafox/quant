import tempfile
import unittest
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from quant.eda.acquisition import (
    AppendOnlyBarLedger, EvidenceClaim, LedgerConflict, SessionSchedule, audit_session_gaps,
    sign_evidence_claim,
)

TEST_REVIEWER_KEY_ID = "phase13-test-reviewer"
TEST_REVIEWER_SECRET = "test-only-secret-do-not-use-in-production"


def bars():
    return pd.DataFrame({
        "source_id": ["demo"], "instrument_id": ["XAUUSD"],
        "bar_start": ["2024-01-01T00:00:00Z"], "bar_end": ["2024-01-02T00:00:00Z"],
        "available_at": ["2024-01-02T00:01:00Z"], "ingested_at": ["2024-01-02T00:02:00Z"],
    })


def trusted_calendar_claim(calendar_id, path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    claim = EvidenceClaim("VENDOR_DOCUMENTATION", str(path), digest, value=calendar_id,
                         reviewed_by="independent reviewer", issuer="synthetic test issuer",
                         retrieved_at="2026-11-06T12:00:00Z", evidence_type="TEST_FIXTURE",
                         validity_start="2020-01-01T00:00:00Z", validity_end="2030-01-01T00:00:00Z",
                         coverage_start="2024-01-01T00:00:00Z", coverage_end="2025-01-01T00:00:00Z",
                         confidence=1.0)
    return sign_evidence_claim(claim, reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET)


class AcquisitionLedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._review_dir = tempfile.TemporaryDirectory()
        policy = Path(cls._review_dir.name) / "reviewers.json"
        policy.write_text(json.dumps({"reviewers": {TEST_REVIEWER_KEY_ID: TEST_REVIEWER_SECRET}}))
        cls._review_env = patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(policy)})
        cls._review_env.start()
        cls.addClassCleanup(cls._review_env.stop)
        cls.addClassCleanup(cls._review_dir.cleanup)
    def test_verified_session_schedule_separates_missing_bars_from_closures(self):
        expected = [f"2024-01-{day:02d}T00:00:00Z" for day in (1, 2, 3, 5)]
        evidence_path = Path(__file__).resolve()
        evidence = trusted_calendar_claim("fixture-calendar", evidence_path)
        schedule = SessionSchedule("fixture-calendar", "1D", "UTC", expected[0],
                                   "2024-01-06T00:00:00Z", expected, evidence)

        complete = audit_session_gaps([expected[i] for i in (0, 1, 2, 3)], schedule)
        self.assertEqual(complete["status"], "NO_MISSING_SCHEDULED_BARS")
        self.assertEqual(complete["gaps"][0]["classification"], "SCHEDULED_CLOSURE")

        missing = audit_session_gaps([expected[i] for i in (0, 2, 3)], schedule)
        self.assertEqual(missing["status"], "MISSING_SCHEDULED_BARS")
        self.assertEqual(missing["gaps"][0]["classification"], "MISSING_SCHEDULED_BARS")
        self.assertEqual(missing["gaps"][0]["missing_bar_starts"], [expected[1].replace("Z", "+00:00")])

        boundary_missing = audit_session_gaps(
            [expected[1]], schedule, collection_start=expected[0], collection_end=expected[2])
        self.assertEqual(boundary_missing["status"], "MISSING_SCHEDULED_BARS")
        self.assertEqual(boundary_missing["audit_scope"], "declared_collection_window")
        self.assertEqual(sum(len(gap["missing_bar_starts"]) for gap in boundary_missing["gaps"]), 2)

    def test_unverified_calendar_never_classifies_closure_or_missing_session(self):
        expected = ["2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z", "2024-01-05T00:00:00Z"]
        evidence = EvidenceClaim("PROVIDER_RESPONSE", "unreviewed response", "b" * 64,
                                value="fixture-calendar")
        schedule = SessionSchedule("fixture-calendar", "1D", "UTC", expected[0],
                                   "2024-01-06T00:00:00Z", expected, evidence)
        result = audit_session_gaps([expected[0], expected[2]], schedule)
        self.assertEqual(result["status"], "CALENDAR_UNVERIFIED")
        self.assertEqual(result["gaps"], [])

    def test_session_schedule_rejects_naive_expected_clock_and_out_of_coverage_observations(self):
        evidence_path = Path(__file__).resolve()
        evidence = trusted_calendar_claim("fixture-calendar", evidence_path)
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            SessionSchedule("fixture-calendar", "1D", "UTC", "2024-01-01T00:00:00Z",
                            "2024-01-03T00:00:00Z", ["2024-01-01 00:00:00"], evidence)
        schedule = SessionSchedule("fixture-calendar", "1D", "UTC", "2024-01-01T00:00:00Z",
                                   "2024-01-03T00:00:00Z", ["2024-01-01T00:00:00Z"], evidence)
        self.assertEqual(audit_session_gaps(["2024-01-04T00:00:00Z"], schedule)["status"],
                         "BLOCKED_SCHEDULE_COVERAGE")

    def test_append_is_immutable_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = AppendOnlyBarLedger(Path(directory) / "bars.jsonl")
            first = ledger.append(bars(), evidence_reference="fixture")
            replay = ledger.append(bars(), evidence_reference="fixture")
            self.assertEqual(first["batch_sha256"], replay["batch_sha256"])
            self.assertEqual(replay["status"], "IDEMPOTENT_REPLAY")
            self.assertEqual(first["identity_status"], "UNVERIFIED")
            self.assertEqual(len(ledger.path.read_text().splitlines()), 1)

    def test_rewrite_and_naive_clock_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = AppendOnlyBarLedger(Path(directory) / "bars.jsonl")
            ledger.append(bars(), evidence_reference="fixture")
            changed = bars()
            changed.loc[0, "available_at"] = "2024-01-02T00:03:00Z"
            with self.assertRaises(LedgerConflict):
                ledger.append(changed, evidence_reference="revision")
            naive = bars()
            naive.loc[0, "bar_start"] = "2024-01-01 00:00:00"
            with self.assertRaisesRegex(ValueError, "timezone-aware"):
                AppendOnlyBarLedger(Path(directory) / "other.jsonl").append(naive, evidence_reference="fixture")

    def test_explicit_cadence_detects_missing_intervals_without_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = AppendOnlyBarLedger(Path(directory) / "bars.jsonl")
            observed = pd.concat([bars(), bars().assign(
                bar_start="2024-01-04T00:00:00Z", bar_end="2024-01-05T00:00:00Z",
                available_at="2024-01-05T00:01:00Z", ingested_at="2024-01-05T00:02:00Z")], ignore_index=True)
            entry = ledger.append(observed, evidence_reference="fixture", expected_interval="1D")
            self.assertEqual(entry["gap_status"], "GAPS_DETECTED")
            self.assertEqual(entry["gaps"][0]["missing_intervals"], 2)
            self.assertEqual(ledger.append(observed, evidence_reference="fixture", expected_interval="1D")["status"],
                             "IDEMPOTENT_REPLAY")

    def test_ledger_record_checksum_detects_gap_metadata_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = AppendOnlyBarLedger(Path(directory) / "bars.jsonl")
            ledger.append(bars(), evidence_reference="fixture", expected_interval="1D")
            rows = ledger.path.read_text().splitlines()
            record = __import__("json").loads(rows[0])
            record["gap_status"] = "GAPS_DETECTED"
            ledger.path.write_text(__import__("json").dumps(record) + "\n")
            with self.assertRaisesRegex(LedgerConflict, "record checksum"):
                ledger.append(bars(), evidence_reference="different")


if __name__ == "__main__":
    unittest.main()
