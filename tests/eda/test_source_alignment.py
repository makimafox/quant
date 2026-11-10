from __future__ import annotations

import unittest
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from quant.eda.acquisition.contracts import EvidenceClaim, SessionSchedule, sign_evidence_claim
from quant.eda.source_alignment import build_source_capability_matrix, join_pit_market_observations


ROOT = Path(__file__).resolve().parents[2]
TEST_REVIEWER_KEY_ID = "phase13-test-reviewer"
TEST_REVIEWER_SECRET = "test-only-secret-do-not-use-in-production"


class SourceCapabilityTests(unittest.TestCase):
    def test_local_matrix_has_asset_and_vintage_blocks_and_no_auto_promotion(self):
        matrix = build_source_capability_matrix(ROOT)
        assets = {item["asset_class"] for item in matrix["sources"]}
        self.assertTrue({"gold", "silver", "DXY", "equity_index", "VIX", "macro", "cot"} <= assets)
        self.assertEqual(matrix["verified_pit_data_status"], "BLOCKED")
        self.assertTrue(all(item["predictive_eligibility"] == "BLOCKED" for item in matrix["sources"]))
        xau = next(item for item in matrix["sources"] if item["source_id"] == "XAUUSD")
        self.assertEqual(xau["event_or_session_clock_status"], "UNKNOWN_DATE_LABELS_ONLY")
        self.assertIn("available_at", xau["missing_evidence"])
        cpi = next(item for item in matrix["sources"] if item["source_id"] == "CPIAUCSL")
        self.assertTrue(any("vintage" in reason for reason in cpi["missing_evidence"]))
        cot = next(item for item in matrix["sources"] if item["asset_class"] == "cot")
        self.assertTrue(any("publication" in reason for reason in cot["missing_evidence"]))


class PITMarketJoinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._review_dir = TemporaryDirectory()
        policy = Path(cls._review_dir.name) / "reviewers.json"
        policy.write_text(json.dumps({"reviewers": {TEST_REVIEWER_KEY_ID: TEST_REVIEWER_SECRET}}))
        cls._review_env = patch.dict(os.environ, {"QUANT_TRUSTED_REVIEWERS_FILE": str(policy)})
        cls._review_env.start()
        cls.addClassCleanup(cls._review_env.stop)
        cls.addClassCleanup(cls._review_dir.cleanup)

    def setUp(self):
        evidence_path = Path(__file__).resolve()
        evidence_hash = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        evidence_metadata = {"issuer": "synthetic fixture issuer", "retrieved_at": "2026-11-06T12:00:00Z",
                             "evidence_type": "TEST_FIXTURE", "validity_start": "2020-01-01T00:00:00Z",
                             "validity_end": "2030-01-01T00:00:00Z", "coverage_start": "2024-01-01T00:00:00Z",
                             "coverage_end": "2025-01-01T00:00:00Z", "confidence": 1.0}
        self.evidence = {
            name: sign_evidence_claim(EvidenceClaim("INDEPENDENT_AUDIT", str(evidence_path), evidence_hash,
                                                    value=value, reviewed_by="fixture reviewer", **evidence_metadata),
                                      reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET)
            for name, value in {
                "source_identity": "fixture-feed", "instrument_id": "XAGUSD",
                "clock_semantics": "fixture explicit UTC clocks",
                "session_calendar": "fixture calendar", "rights": "fixture only",
            }.items()
        }
        self.decisions = pd.DataFrame({
            "decision_id": [1, 2, 3],
            "decision_time": pd.to_datetime(["2024-03-10T07:15:00Z", "2024-03-10T07:30:00Z", "2024-03-10T08:00:00Z"]),
            "session": ["NY-DST", "NY-DST", "NY-DST"],
        })
        self.observations = pd.DataFrame({
            "source_id": ["fixture-feed", "fixture-feed"],
            "instrument": ["XAGUSD", "XAGUSD"],
            "bar_start_time": pd.to_datetime(["2024-03-10T06:00:00Z", "2024-03-10T07:00:00Z"]),
            "completed_at": pd.to_datetime(["2024-03-10T07:00:00Z", "2024-03-10T07:10:00Z"]),
            "available_at": pd.to_datetime(["2024-03-10T07:05:00Z", "2024-03-10T07:20:00Z"]),
            "value": [20.0, 21.0], "session": ["NY-DST", "NY-DST"], "is_complete": [True, True],
        })

    def _join(self, **kwargs):
        observations = kwargs.pop("observations", self.observations)
        args = dict(decision_time="decision_time", available_at="available_at", value_columns=["value"],
                    decision_id="decision_id", observation_key=["source_id", "instrument", "bar_start_time"],
                    evidence_claims=self.evidence, max_age="1h", decision_session="session",
                    observation_session="session", session_schedule=SessionSchedule(
                        "fixture calendar", "1h", "UTC", "2024-03-10T06:00:00Z", "2024-03-10T08:00:00Z",
                        ["2024-03-10T06:00:00Z", "2024-03-10T07:00:00Z"], self.evidence["session_calendar"]))
        args.update(kwargs)
        return join_pit_market_observations(self.decisions, observations, **args)

    def test_strict_available_at_and_decision_time_including_boundary(self):
        result = self._join()
        self.assertEqual(result["source__value"].tolist(), [20.0, 21.0, 21.0])
        self.assertEqual(result["source__pit_status"].tolist(), ["PASS"] * 3)
        self.assertLessEqual(pd.Timestamp(result.loc[1, "source__available_at"]), result.loc[1, "decision_time"])

    def test_uri_only_evidence_stays_blocked_even_when_clocked(self):
        claims = {name: sign_evidence_claim(EvidenceClaim("INDEPENDENT_AUDIT", "evidence://fixture", "a" * 64,
                                                          value=claim.value, reviewed_by="fixture reviewer",
                                                          issuer="fixture", retrieved_at="2026-11-06T12:00:00Z",
                                                          evidence_type="TEST_FIXTURE", validity_start="2020-01-01T00:00:00Z",
                                                          validity_end="2030-01-01T00:00:00Z", coverage_start="2024-01-01T00:00:00Z",
                                                          coverage_end="2025-01-01T00:00:00Z", confidence=1.0),
                                            reviewer_key_id=TEST_REVIEWER_KEY_ID, secret=TEST_REVIEWER_SECRET)
                  for name, claim in self.evidence.items()}
        result = self._join(evidence_claims=claims)
        self.assertEqual(result["source__pit_status"].tolist(), ["BLOCKED"] * 3)
        self.assertTrue(all("source_evidence_not_verified" in reason for reason in result["source__pit_reason"]))

    def test_exploratory_mode_never_reports_pit_pass(self):
        result = self._join(verified_mode=False)
        self.assertEqual(result["source__pit_status"].tolist(), ["BLOCKED"] * 3)
        self.assertTrue(all("exploratory joins cannot be PIT-eligible" in reason
                            for reason in result["source__pit_reason"]))

    def test_stale_or_session_mismatched_values_are_blocked(self):
        stale = self._join(max_age="1min")
        self.assertEqual(stale.loc[2, "source__pit_reason"], "matched_observation_stale")
        self.observations.loc[1, "session"] = "EU"
        mismatch = self._join()
        self.assertEqual(mismatch.loc[1, "source__pit_reason"], "session_mismatch")

    def test_rejects_duplicate_keys_nonmonotonic_and_naive_clocks(self):
        duplicate = pd.concat([self.observations, self.observations.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate observation keys"):
            self._join(observations=duplicate)
        unordered = self.observations.iloc[::-1].reset_index(drop=True)
        with self.assertRaisesRegex(ValueError, "monotonic"):
            self._join(observations=unordered)
        naive = self.observations.copy()
        naive["available_at"] = naive["available_at"].dt.tz_localize(None)
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            self._join(observations=naive)

    def test_rejects_availability_before_completed_bar(self):
        invalid = self.observations.copy()
        invalid.loc[0, "available_at"] = pd.Timestamp("2024-03-10T06:30:00Z")
        with self.assertRaisesRegex(ValueError, "cannot precede bar completion"):
            self._join(observations=invalid)

    def test_nonfinal_or_unknown_completion_blocks_verified_join(self):
        incomplete = self.observations.copy()
        incomplete.loc[1, "is_complete"] = False
        result = self._join(observations=incomplete)
        self.assertEqual(result.loc[1, "source__pit_status"], "BLOCKED")
        self.assertEqual(result.loc[1, "source__pit_reason"], "bar_completion_status_unknown_or_nonfinal")
        missing = self.observations.drop(columns="completed_at")
        with self.assertRaisesRegex(ValueError, "require explicit"):
            self._join(observations=missing)

    def test_missing_session_schedule_blocks_verified_join(self):
        result = self._join(session_schedule=None)
        self.assertEqual(result["source__pit_status"].tolist(), ["BLOCKED"] * 3)
        self.assertTrue(all("session_schedule" in reason for reason in result["source__pit_reason"]))

    def test_verified_schedule_surfaces_a_missing_scheduled_bar(self):
        result = self._join(observations=self.observations.iloc[[0]].copy())
        self.assertEqual(set(result["source__session_gap_status"]), {"MISSING_SCHEDULED_BARS"})
        self.assertTrue(all("session_schedule_or_gap_audit" in reason
                            for reason in result["source__pit_reason"]))

    def test_mixed_source_or_nonfinite_matched_value_is_rejected(self):
        mixed = self.observations.copy()
        mixed.loc[1, "source_id"] = "other-feed"
        with self.assertRaisesRegex(ValueError, "mixed source/feed"):
            self._join(observations=mixed)
        invalid = self.observations.copy()
        invalid.loc[1, "value"] = float("nan")
        result = self._join(observations=invalid)
        self.assertEqual(result.loc[1, "source__pit_status"], "BLOCKED")
        self.assertEqual(result.loc[1, "source__pit_reason"], "matched_feature_value_missing_or_nonfinite")


if __name__ == "__main__":
    unittest.main()
