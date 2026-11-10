import unittest

import pandas as pd

from quant.eda.pit_features import audit_feature_availability


class FeatureAvailabilityTests(unittest.TestCase):
    def setUp(self):
        index = pd.RangeIndex(3)
        self.decisions = pd.DataFrame({
            "decision_time": pd.to_datetime([
                "2025-01-02T10:00:00Z", "2025-01-02T10:05:00Z", "2025-01-02T10:10:00Z"
            ])
        }, index=index)
        self.rows = pd.DataFrame({
            "event_time": pd.to_datetime(["2025-01-02T09:50:00Z", "2025-01-02T09:55:00Z", "2025-01-02T10:00:00Z"]),
            "bar_start": pd.to_datetime(["2025-01-02T09:45:00Z", "2025-01-02T09:50:00Z", "2025-01-02T09:55:00Z"]),
            "bar_end": pd.to_datetime(["2025-01-02T09:50:00Z", "2025-01-02T09:55:00Z", "2025-01-02T10:00:00Z"]),
            "bar_completed_at": pd.to_datetime(["2025-01-02T09:50:01Z", "2025-01-02T09:55:01Z", "2025-01-02T10:00:01Z"]),
            "available_at": pd.to_datetime(["2025-01-02T09:50:02Z", "2025-01-02T09:55:02Z", "2025-01-02T10:00:02Z"]),
            "ingested_at": pd.to_datetime(["2025-01-02T09:50:03Z", "2025-01-02T09:55:03Z", "2025-01-02T10:00:03Z"]),
            "is_complete": [True, True, True],
        }, index=index)

    def audit(self, offsets=(-1, 0), **kwargs):
        return audit_feature_availability(
            self.decisions, self.rows, decision_time_column="decision_time",
            feature_dependency_offsets={"feature": offsets},
            source_audit={"status": "PIT_ELIGIBLE_FOR_REVIEW"}, **kwargs,
        )

    def test_known_at_is_latest_availability_or_ingestion_across_window(self):
        result = self.audit()
        row = result["features"]["feature"]["rows"][1]
        self.assertEqual(row["status"], "PIT_ELIGIBLE_FOR_REVIEW")
        self.assertEqual(row["known_at"], "2025-01-02T09:55:03+00:00")
        self.assertEqual(row["dependency_positions"], [0, 1])

    def test_delayed_ingestion_after_decision_blocks_and_preserves_known_at(self):
        self.rows.loc[1, "ingested_at"] = pd.Timestamp("2025-01-02T10:06:00Z")
        row = self.audit(offsets=(0,))["features"]["feature"]["rows"][1]
        self.assertEqual(row["status"], "BLOCKED")
        self.assertEqual(row["known_at"], "2025-01-02T10:06:00+00:00")
        self.assertTrue(any("known_at" in reason for reason in row["blocking_reasons"]))

    def test_missing_ingestion_fails_closed_for_retrospective_pit(self):
        self.rows.loc[1, "ingested_at"] = pd.NaT
        row = self.audit(offsets=(0,))["features"]["feature"]["rows"][1]
        self.assertEqual(row["status"], "BLOCKED")
        self.assertTrue(any("ingested_at" in reason for reason in row["blocking_reasons"]))

    def test_late_available_at_blocks_even_when_ingestion_is_earlier(self):
        self.rows.loc[1, "available_at"] = pd.Timestamp("2025-01-02T10:06:00Z")
        self.rows.loc[1, "ingested_at"] = pd.Timestamp("2025-01-02T10:06:01Z")
        row = self.audit(offsets=(0,))["features"]["feature"]["rows"][1]
        self.assertEqual(row["status"], "BLOCKED")

    def test_bar_completion_and_completeness_are_enforced(self):
        self.rows.loc[1, "bar_completed_at"] = pd.Timestamp("2025-01-02T09:54:59Z")
        self.rows.loc[1, "available_at"] = pd.Timestamp("2025-01-02T09:55:02Z")
        self.rows.loc[1, "is_complete"] = False
        row = self.audit(offsets=(0,))["features"]["feature"]["rows"][1]
        self.assertEqual(row["status"], "BLOCKED")
        self.assertTrue(any("before bar_end" in reason for reason in row["blocking_reasons"]))
        self.assertTrue(any("incomplete" in reason for reason in row["blocking_reasons"]))

    def test_lookahead_offsets_rejected(self):
        with self.assertRaisesRegex(ValueError, "look-ahead"):
            self.audit(offsets=(0, 1))

    def test_missing_timestamp_does_not_silently_fill(self):
        self.rows.loc[1, "available_at"] = pd.NaT
        row = self.audit(offsets=(0,))["features"]["feature"]["rows"][1]
        self.assertEqual(row["status"], "BLOCKED")
        self.assertIsNone(row["known_at"])
        self.assertTrue(any("available_at" in reason for reason in row["blocking_reasons"]))

    def test_timezone_offsets_are_normalized_and_naive_decisions_rejected(self):
        self.decisions.loc[1, "decision_time"] = pd.Timestamp("2025-01-02T05:05:00-05:00")
        self.assertEqual(self.audit(offsets=(0,))["features"]["feature"]["rows"][1]["status"], "PIT_ELIGIBLE_FOR_REVIEW")
        self.decisions["decision_time"] = self.decisions["decision_time"].astype(object)
        self.decisions.loc[1, "decision_time"] = pd.Timestamp("2025-01-02 10:05:00")
        row = self.audit(offsets=(0,))["features"]["feature"]["rows"][1]
        self.assertEqual(row["status"], "BLOCKED")

    def test_ambiguous_local_source_time_is_rejected(self):
        # New York's 01:30 occurs twice on this fall-back date. No fold is inferred.
        self.rows.loc[1, "available_at"] = "2025-11-02 01:30:00"
        row = self.audit(offsets=(0,), source_timezone="America/New_York")["features"]["feature"]["rows"][1]
        self.assertEqual(row["status"], "BLOCKED")
        self.assertTrue(any("available_at" in reason for reason in row["blocking_reasons"]))

    def test_age_policy_can_block_stale_rows(self):
        result = self.audit(offsets=(0,), max_age="1s")
        row = result["features"]["feature"]["rows"][1]
        self.assertEqual(row["status"], "BLOCKED")
        self.assertTrue(any("max_age" in reason for reason in row["blocking_reasons"]))

    def test_timestamps_alone_do_not_pass_source_evidence_contract(self):
        result = audit_feature_availability(
            self.decisions, self.rows, decision_time_column="decision_time",
            feature_dependency_offsets={"feature": (0,)}, source_audit=None,
        )
        row = result["features"]["feature"]["rows"][1]
        self.assertEqual(result["status"], "BLOCKED")
        self.assertIsNotNone(row["known_at"])
        self.assertTrue(any("source evidence contract" in reason for reason in row["blocking_reasons"]))


if __name__ == "__main__":
    unittest.main()
