from __future__ import annotations

import unittest
import hashlib
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from quant.eda.acquisition.contracts import EvidenceClaim
from quant.eda.acquisition.contracts import sign_evidence_claim
from quant.eda.pit_contract import (
    PITClocks,
    PITDependency,
    audit_pit_feature,
)

TEST_REVIEWER_KEY_ID = "phase13-test-reviewer"
TEST_REVIEWER_SECRET = "test-only-secret-do-not-use-in-production"


def trusted_claims(source_id: str = "feed-1") -> dict[str, EvidenceClaim]:
    evidence_path = Path(__file__).resolve()
    evidence_hash = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    evidence_metadata = {"issuer": "synthetic fixture issuer", "retrieved_at": "2026-11-06T12:00:00Z",
                         "evidence_type": "TEST_FIXTURE", "validity_start": "2020-01-01T00:00:00Z",
                         "validity_end": "2030-01-01T00:00:00Z", "coverage_start": "2024-01-01T00:00:00Z",
                         "coverage_end": "2030-01-01T00:00:00Z", "confidence": 1.0}
    return {
        "source_id": sign_evidence_claim(EvidenceClaim("INDEPENDENT_AUDIT", str(evidence_path), evidence_hash,
                                                        value=source_id, reviewed_by="reviewer", **evidence_metadata),
                                          reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET),
        "instrument_id": sign_evidence_claim(EvidenceClaim("VENDOR_DOCUMENTATION", str(evidence_path), evidence_hash,
                                                            value="XAUUSD", reviewed_by="reviewer", **evidence_metadata),
                                              reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET),
        "clock_semantics": sign_evidence_claim(EvidenceClaim("VENDOR_DOCUMENTATION", str(evidence_path), evidence_hash,
                                                              value="explicit UTC clocks", reviewed_by="reviewer", **evidence_metadata),
                                                reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET),
        "session_calendar": sign_evidence_claim(EvidenceClaim("VENDOR_DOCUMENTATION", str(evidence_path), evidence_hash,
                                                               value="fixture calendar", reviewed_by="reviewer", **evidence_metadata),
                                                 reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET),
        "revision_policy": sign_evidence_claim(EvidenceClaim("VENDOR_DOCUMENTATION", str(evidence_path), evidence_hash,
                                                              value="fixture revisions", reviewed_by="reviewer", **evidence_metadata),
                                                reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET),
        "rights": sign_evidence_claim(EvidenceClaim("INDEPENDENT_AUDIT", str(evidence_path), evidence_hash,
                                                     value="reviewed rights", reviewed_by="reviewer", **evidence_metadata),
                                       reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET),
    }


def clocks(**updates: str) -> PITClocks:
    values = {
        "event_time": "2025-01-02T09:45:00Z",
        "bar_start_time": "2025-01-02T09:45:00Z",
        "bar_end_time": "2025-01-02T09:50:00Z",
        "completed_at": "2025-01-02T09:50:01Z",
        "published_at": "2025-01-02T09:50:02Z",
        "available_at": "2025-01-02T09:50:02Z",
        "ingested_at": "2025-01-02T09:50:03Z",
        "revised_at": None,
    }
    values.update(updates)
    return PITClocks(**values)


def dependency(clock_record: PITClocks | None = None) -> PITDependency:
    return PITDependency("feed-1", "bar-1", clock_record or clocks(), "raw://batch/1",
                         is_complete=True, instrument_id="XAUUSD")


class PITContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._review_dir = tempfile.TemporaryDirectory()
        policy = Path(cls._review_dir.name) / "reviewers.json"
        policy.write_text(json.dumps({"reviewers": {TEST_REVIEWER_KEY_ID: TEST_REVIEWER_SECRET}}))
        cls._review_env = patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(policy)})
        cls._review_env.start()
        cls.addClassCleanup(cls._review_env.stop)
        cls.addClassCleanup(cls._review_dir.cleanup)

    def audit(self, clock_record: PITClocks | None = None, **kwargs):
        kwargs.setdefault("evidence_claims", trusted_claims())
        decision_time = kwargs.pop("decision_time", "2025-01-02T09:50:03Z")
        return audit_pit_feature(
            feature_id="ret_1",
            decision_time=decision_time,
            dependencies=[dependency(clock_record)],
            **kwargs,
        )

    def test_complete_reviewed_lineage_passes_at_inclusive_boundary(self):
        result = self.audit()
        self.assertEqual(result["schema_version"], "1.0.0")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["known_at"], "2025-01-02T09:50:03+00:00")
        self.assertEqual(result["dependencies"][0]["observation_id"], "bar-1")
        self.assertEqual(result["dependencies"][0]["clocks"]["revised_at"]["status"], "UNKNOWN")

    def test_exclusive_boundary_and_latency_reject_same_or_later_known_time(self):
        result = self.audit(boundary="exclusive")
        self.assertEqual(result["status"], "BLOCKED")
        self.assertTrue(any("exclusive boundary" in reason for reason in result["reasons"]))
        delayed = self.audit(latency="1ms")
        self.assertEqual(delayed["status"], "BLOCKED")

    def test_unknown_required_clocks_are_blocked_and_remain_unknown(self):
        result = self.audit(clocks(available_at=None))
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["dependencies"][0]["clocks"]["available_at"]["status"], "UNKNOWN")
        self.assertIsNone(result["known_at"])

    def test_missing_or_nonfinal_bar_status_never_passes(self):
        unknown = audit_pit_feature(feature_id="ret_1", decision_time="2025-01-02T10:00:00Z",
                                    dependencies=[PITDependency("feed-1", "bar-1", clocks())],
                                    evidence_claims=trusted_claims())
        self.assertEqual(unknown["status"], "BLOCKED")
        self.assertTrue(any("completion status UNKNOWN" in reason for reason in unknown["reasons"]))
        incomplete = audit_pit_feature(feature_id="ret_1", decision_time="2025-01-02T10:00:00Z",
                                       dependencies=[PITDependency("feed-1", "bar-1", clocks(), is_complete=False)],
                                       evidence_claims=trusted_claims())
        self.assertEqual(incomplete["status"], "BLOCKED")
        self.assertTrue(any("not final/completed" in reason for reason in incomplete["reasons"]))

    def test_malformed_naive_and_dst_ambiguous_clock_fail(self):
        for value in ("2025-01-02 09:50:00", "2024-11-03 01:30:00", "not-a-time"):
            with self.subTest(value=value):
                result = self.audit(clocks(available_at=value))
                self.assertEqual(result["status"], "FAIL")
                self.assertEqual(result["dependencies"][0]["clocks"]["available_at"]["status"], "INVALID")

    def test_future_known_data_and_clock_order_contradictions_do_not_pass(self):
        future = self.audit(clocks(available_at="2025-01-02T09:50:04Z",
                                   ingested_at="2025-01-02T09:50:05Z"))
        self.assertEqual(future["status"], "BLOCKED")
        contradiction = self.audit(clocks(completed_at="2025-01-02T09:49:59Z"))
        self.assertEqual(contradiction["status"], "FAIL")
        self.assertTrue(any("contradictory clocks" in reason for reason in contradiction["reasons"]))

    def test_nonmonotonic_source_clocks_and_revision_order_fail(self):
        first = clocks(published_at="2025-01-02T09:55:00Z", available_at="2025-01-02T09:57:00Z",
                       ingested_at="2025-01-02T09:58:00Z")
        second = clocks(bar_start_time="2025-01-02T09:55:00Z", bar_end_time="2025-01-02T09:56:00Z",
                        completed_at="2025-01-02T09:56:01Z", published_at="2025-01-02T09:56:02Z",
                        available_at="2025-01-02T09:56:03Z", ingested_at="2025-01-02T09:59:00Z")
        result = audit_pit_feature(feature_id="ret_1", decision_time="2025-01-02T10:00:00Z",
                                   dependencies=[dependency(first), PITDependency("feed-1", "bar-2", second)],
                                   evidence_claims=trusted_claims())
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(any("non-monotonic available_at" in reason for reason in result["reasons"]))
        revision_order = self.audit(clocks(revised_at="2025-01-02T09:50:00Z"))
        self.assertEqual(revision_order["status"], "FAIL")
        self.assertTrue(any("revised_at precedes available_at" in reason for reason in revision_order["reasons"]))

    def test_clock_offsets_normalize_from_bangkok_to_utc(self):
        result = self.audit(clocks(
            event_time="2025-01-02T16:45:00+07:00",
            bar_start_time="2025-01-02T16:45:00+07:00",
            bar_end_time="2025-01-02T16:50:00+07:00",
            completed_at="2025-01-02T16:50:01+07:00",
            published_at="2025-01-02T16:50:02+07:00",
            available_at="2025-01-02T16:50:02+07:00",
            ingested_at="2025-01-02T16:50:03+07:00",
        ))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["known_at"], "2025-01-02T09:50:03+00:00")

    def test_new_york_dst_offset_is_preserved_as_an_absolute_instant(self):
        result = self.audit(clocks(
            event_time="2025-03-09T03:25:00-04:00",
            bar_start_time="2025-03-09T03:25:00-04:00",
            bar_end_time="2025-03-09T03:30:00-04:00",
            completed_at="2025-03-09T03:30:01-04:00",
            published_at="2025-03-09T03:30:02-04:00",
            available_at="2025-03-09T03:30:02-04:00",
            ingested_at="2025-03-09T03:30:03-04:00",
        ), decision_time="2025-03-09T07:30:03Z")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["known_at"], "2025-03-09T07:30:03+00:00")

    def test_revision_after_decision_blocks_using_the_later_version(self):
        result = self.audit(clocks(revised_at="2025-01-02T09:50:04Z"))
        self.assertEqual(result["status"], "BLOCKED")
        self.assertTrue(any("revised_at is future-dated" in reason for reason in result["reasons"]))

    def test_evidence_must_bind_instrument_and_cover_dependency_clocks(self):
        claims = trusted_claims()
        claims["instrument_id"] = sign_evidence_claim(EvidenceClaim(
            "VENDOR_DOCUMENTATION", str(Path(__file__).resolve()), hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            value="XAGUSD", reviewed_by="reviewer", issuer="fixture", retrieved_at="2026-11-06T12:00:00Z",
            evidence_type="TEST_FIXTURE", validity_start="2020-01-01T00:00:00Z",
            validity_end="2030-01-01T00:00:00Z", coverage_start="2024-01-01T00:00:00Z",
            coverage_end="2030-01-01T00:00:00Z", confidence=1.0),
            reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET)
        wrong_instrument = self.audit(evidence_claims=claims)
        self.assertEqual(wrong_instrument["status"], "FAIL")
        self.assertTrue(any("instrument_id conflicts" in reason for reason in wrong_instrument["reasons"]))
        claims = trusted_claims()
        short_coverage = sign_evidence_claim(EvidenceClaim(
            "VENDOR_DOCUMENTATION", str(Path(__file__).resolve()), hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            value="XAUUSD", reviewed_by="reviewer", issuer="fixture", retrieved_at="2026-11-06T12:00:00Z",
            evidence_type="TEST_FIXTURE", validity_start="2020-01-01T00:00:00Z",
            validity_end="2030-01-01T00:00:00Z", coverage_start="2025-01-03T00:00:00Z",
            coverage_end="2030-01-01T00:00:00Z", confidence=1.0),
            reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET)
        claims["clock_semantics"] = short_coverage
        outside_coverage = self.audit(evidence_claims=claims)
        self.assertEqual(outside_coverage["status"], "FAIL")
        self.assertTrue(any("coverage does not contain" in reason for reason in outside_coverage["reasons"]))

    def test_status_string_cannot_replace_structured_evidence(self):
        result = audit_pit_feature(
            feature_id="ret_1", decision_time="2025-01-02T09:50:03Z",
            dependencies=[dependency()], evidence_claims=None,
        )
        self.assertEqual(result["status"], "BLOCKED")
        self.assertTrue(any("required evidence claims missing" in reason for reason in result["reasons"]))

    def test_unreviewed_or_conflicted_evidence_fails_closed(self):
        claims = trusted_claims()
        claims["rights"] = EvidenceClaim("USER_ENTRY", str(Path(__file__).resolve()), "e" * 64,
                                          value="approved", reviewed_by="reviewer")
        result = self.audit(evidence_claims=claims)
        self.assertEqual(result["status"], "BLOCKED")

    def test_uri_or_hash_only_claim_cannot_authenticate_source(self):
        claims = trusted_claims()
        claims["rights"] = EvidenceClaim("INDEPENDENT_AUDIT", "evidence://rights", "d" * 64,
                                          value="approved", reviewed_by="reviewer",
                                          issuer="issuer", retrieved_at="2026-11-06T12:00:00Z",
                                          evidence_type="TEST_FIXTURE", validity_start="2020-01-01T00:00:00Z",
                                          validity_end="2030-01-01T00:00:00Z", coverage_start="2024-01-01T00:00:00Z",
                                          coverage_end="2030-01-01T00:00:00Z", confidence=1.0)
        result = self.audit(evidence_claims=claims)
        self.assertEqual(result["status"], "BLOCKED")

    def test_self_asserted_review_fields_without_external_trust_key_stay_blocked(self):
        with patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": ""}):
            result = self.audit()
        self.assertEqual(result["status"], "BLOCKED")
        self.assertTrue(any("required evidence claims missing" in reason for reason in result["reasons"]))

    def test_multiple_dependencies_require_each_lineage_clock(self):
        result = audit_pit_feature(
            feature_id="spread", decision_time="2025-01-02T10:00:00Z",
            dependencies=[dependency(), PITDependency("feed-1", "bar-2", clocks(ingested_at=None))],
            evidence_claims=trusted_claims(),
        )
        self.assertEqual(result["status"], "BLOCKED")
        self.assertIsNone(result["known_at"])
        self.assertEqual(len(result["dependencies"]), 2)


if __name__ == "__main__":
    unittest.main()
