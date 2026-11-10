import unittest
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
import tempfile
from unittest.mock import patch

import pandas as pd

from quant.eda.acquisition import (
    BarBatch, BarRequest, EvidenceClaim, EvidenceStatus, audit_bar_batch,
    SessionSchedule, evidence_artifact_status, sign_evidence_claim,
)

TEST_REVIEWER_KEY_ID = "phase13-test-reviewer"
TEST_REVIEWER_SECRET = "test-only-secret-do-not-use-in-production"


def evidence_claims(origin="INDEPENDENT_AUDIT"):
    evidence_path = Path(__file__).resolve()
    evidence_hash = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    metadata = {"issuer": "synthetic fixture issuer", "retrieved_at": "2026-11-06T12:00:00Z",
                "evidence_type": "TEST_FIXTURE", "validity_start": "2020-01-01T00:00:00Z",
                "validity_end": "2030-01-01T00:00:00Z", "coverage_start": "2024-01-01T00:00:00Z",
                "coverage_end": "2025-01-01T00:00:00Z", "confidence": 1.0}
    static_values = {
        "source_id": "fixture-feed", "instrument_id": "XAUUSD",
        "price_basis": "spot-mid", "bar_interval": "1d",
        "session_calendar": "fixture-24x5", "clock_timezone": "UTC",
        "raw_time_encoding": "iso8601-offset",
    }
    claims = {
        name: sign_evidence_claim(EvidenceClaim(origin, str(evidence_path), evidence_hash, value=value,
                                                reviewed_by="test-reviewer", **metadata),
                                  reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET)
        for name, value in static_values.items()
    }
    for name in ("event_time", "bar_start", "bar_end", "bar_completed_at", "available_at"):
        claims[name] = sign_evidence_claim(EvidenceClaim(origin, str(evidence_path), evidence_hash,
                                                         reviewed_by="test-reviewer", **metadata),
                                           reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET)
    return claims


def valid_batch(origin="INDEPENDENT_AUDIT"):
    bars = pd.DataFrame({
        "source_id": ["fixture-feed"], "instrument_id": ["XAUUSD"],
        "clock_timezone": ["UTC"], "raw_time_encoding": ["iso8601-offset"],
        "event_time": ["2024-01-02T00:00:00Z"],
        "bar_start": ["2024-01-01T00:00:00Z"],
        "bar_end": ["2024-01-02T00:00:00Z"],
        "bar_completed_at": ["2024-01-02T00:01:00Z"],
        "available_at": ["2024-01-02T00:02:00Z"],
        "ingested_at": ["2024-01-02T00:03:00Z"],
        "is_complete": [True],
    })
    request = BarRequest("fixture-feed", "XAUUSD", "1d", "spot-mid", "UTC", "fixture-24x5")
    claims = evidence_claims(origin)
    schedule = SessionSchedule("fixture-24x5", "1d", "UTC", "2024-01-01T00:00:00Z",
                               "2024-01-02T00:00:00Z", ["2024-01-01T00:00:00Z"],
                               claims["session_calendar"])
    return BarBatch(request, bars, adapter_id="fixture-adapter", evidence=claims,
                    observed_metadata={"price_basis": "spot-mid", "bar_interval": "1d",
                                       "session_calendar": "fixture-24x5"},
                    session_schedule=schedule)


class AcquisitionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._review_dir = tempfile.TemporaryDirectory()
        policy = Path(cls._review_dir.name) / "reviewers.json"
        policy.write_text(json.dumps({"reviewers": {TEST_REVIEWER_KEY_ID: TEST_REVIEWER_SECRET}}))
        cls._review_env = patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(policy)})
        cls._review_env.start()
        cls.addClassCleanup(cls._review_env.stop)
        cls.addClassCleanup(cls._review_dir.cleanup)

    def test_only_reviewed_documented_or_independently_audited_claims_verify(self):
        evidence_path = Path(__file__).resolve()
        metadata = {"issuer": "issuer", "retrieved_at": "2026-11-06T12:00:00Z", "evidence_type": "TEST_FIXTURE",
                    "validity_start": "2020-01-01T00:00:00Z", "validity_end": "2030-01-01T00:00:00Z",
                    "coverage_start": "2024-01-01T00:00:00Z", "coverage_end": "2025-01-01T00:00:00Z",
                    "confidence": 1.0}
        allowed = sign_evidence_claim(EvidenceClaim("INDEPENDENT_AUDIT", str(evidence_path),
                                                    hashlib.sha256(evidence_path.read_bytes()).hexdigest(), value="x",
                                                    reviewed_by="reviewer", **metadata),
                                      reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET)
        response = EvidenceClaim("PROVIDER_RESPONSE", "response", "c" * 64, value="x", reviewed_by="reviewer")
        no_hash = EvidenceClaim("VENDOR_DOCUMENTATION", "docs", None, value="x", reviewed_by="reviewer")
        conflict = EvidenceClaim("INDEPENDENT_AUDIT", "ref", "c" * 64, value="x",
                                 reviewed_by="reviewer", conflict=True)
        self.assertEqual(allowed.status, EvidenceStatus.UNVERIFIED)
        self.assertEqual(evidence_artifact_status(allowed), EvidenceStatus.VERIFIED)
        self.assertEqual(response.status, EvidenceStatus.UNVERIFIED)
        self.assertEqual(no_hash.status, EvidenceStatus.MISSING)
        self.assertEqual(conflict.status, EvidenceStatus.CONFLICTED)
        self.assertEqual(EvidenceClaim("VENDOR_DOCUMENTATION", "ref", "a" * 64,
                                       value="x", reviewed_by="reviewer").status,
                         EvidenceStatus.UNVERIFIED)

    def test_complete_audited_batch_is_eligible_only_for_review(self):
        batch = valid_batch()
        audit = audit_bar_batch(batch, decision_time=pd.Series(["2024-01-02T00:05:00Z"]))
        self.assertEqual(audit["status"], "PIT_ELIGIBLE_FOR_REVIEW")
        self.assertEqual(audit["adapter_id"], "fixture-adapter")
        self.assertIn("source_revision", audit)
        self.assertEqual(audit["session_gap_audit"]["status"], "NO_MISSING_SCHEDULED_BARS")

    def test_missing_or_conflicting_schedule_blocks_batch_review(self):
        batch = replace(valid_batch(), session_schedule=None)
        audit = audit_bar_batch(batch, decision_time=pd.Series(["2024-01-02T00:05:00Z"]))
        self.assertEqual(audit["status"], "BLOCKED")
        self.assertEqual(audit["session_gap_audit"]["status"], "BLOCKED_NO_EXPLICIT_SCHEDULE")

        original = valid_batch()
        batch = replace(original, session_schedule=SessionSchedule(
            "different-calendar", "1d", "UTC", "2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z",
            ["2024-01-01T00:00:00Z"], original.evidence["session_calendar"]))
        self.assertEqual(audit_bar_batch(
            batch, decision_time=pd.Series(["2024-01-02T00:05:00Z"]))["session_gap_audit"]["status"],
            "SCHEDULE_CONTRACT_CONFLICT")

    def test_provider_response_only_and_missing_clocks_fail_closed(self):
        response_only = audit_bar_batch(
            valid_batch(origin="PROVIDER_RESPONSE"),
            decision_time=pd.Series(["2024-01-02T00:05:00Z"]))
        self.assertEqual(response_only["status"], "BLOCKED")
        self.assertEqual(response_only["evidence_claims"]["source_id"]["status"], "UNVERIFIED")

        batch = valid_batch()
        batch.bars.drop(columns="available_at", inplace=True)
        missing_clock = audit_bar_batch(batch, decision_time=pd.Series(["2024-01-02T00:05:00Z"]))
        self.assertEqual(missing_clock["status"], "BLOCKED")

    def test_request_configuration_never_fills_missing_observed_identity(self):
        batch = valid_batch()
        batch.bars.drop(columns=["source_id", "instrument_id"], inplace=True)
        batch = BarBatch(batch.request, batch.bars, adapter_id=batch.adapter_id,
                         evidence=batch.evidence, observed_metadata=batch.observed_metadata)
        audit = audit_bar_batch(batch, decision_time=pd.Series(["2024-01-02T00:05:00Z"]))
        self.assertEqual(audit["status"], "BLOCKED")
        self.assertTrue(any("observed source metadata is missing" in blocker for blocker in audit["blockers"]))

    def test_dst_fold_wall_clock_is_not_silently_accepted(self):
        batch = valid_batch()
        for field in ("event_time", "bar_start", "bar_end", "bar_completed_at", "available_at", "ingested_at"):
            batch.bars[field] = ["2024-11-03 01:30:00"]
        batch.bars["clock_timezone"] = "America/New_York"
        request = BarRequest("fixture-feed", "XAUUSD", "1d", "spot-mid", "America/New_York", "fixture-24x5")
        claims = dict(batch.evidence)
        evidence_path = Path(__file__).resolve()
        evidence_hash = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        metadata = {"issuer": "synthetic fixture issuer", "retrieved_at": "2026-11-06T12:00:00Z",
                    "evidence_type": "TEST_FIXTURE", "validity_start": "2020-01-01T00:00:00Z",
                    "validity_end": "2030-01-01T00:00:00Z", "coverage_start": "2024-01-01T00:00:00Z",
                    "coverage_end": "2025-01-01T00:00:00Z", "confidence": 1.0}
        claims["clock_timezone"] = sign_evidence_claim(EvidenceClaim(
            "INDEPENDENT_AUDIT", str(evidence_path), evidence_hash, value="America/New_York",
            reviewed_by="test-reviewer", **metadata), reviewer_key_id=TEST_REVIEWER_KEY_ID,
            secret=TEST_REVIEWER_SECRET)
        claims["raw_time_encoding"] = sign_evidence_claim(EvidenceClaim(
            "INDEPENDENT_AUDIT", str(evidence_path), evidence_hash, value="local-wall-clock",
            reviewed_by="test-reviewer", **metadata), reviewer_key_id=TEST_REVIEWER_KEY_ID,
            secret=TEST_REVIEWER_SECRET)
        batch = BarBatch(request, batch.bars, adapter_id=batch.adapter_id, evidence=claims,
                         observed_metadata={"price_basis": "spot-mid", "bar_interval": "1d",
                                            "session_calendar": "fixture-24x5"})
        batch.bars["raw_time_encoding"] = "local-wall-clock"
        audit = audit_bar_batch(batch, decision_time=pd.Series(["2024-11-03 02:00:00"]))
        self.assertEqual(audit["status"], "BLOCKED")
        self.assertTrue(any("timezone-aware" in finding.get("detail", "")
                            for finding in audit["time_audit"]["findings"]))


if __name__ == "__main__":
    unittest.main()
