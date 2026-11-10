from __future__ import annotations

import unittest

import pandas as pd

from quant.eda.datasets import join_latest_available_release


class PointInTimeJoinTests(unittest.TestCase):
    def setUp(self):
        self.decisions = pd.DataFrame({
            "decision_time": pd.to_datetime([
                "2024-01-09T12:00:00Z", "2024-01-15T12:00:00Z",
                "2024-01-25T12:00:00Z", "2024-02-15T12:00:00Z",
                "2024-03-05T12:00:00Z",
            ]),
            "row_id": list("abcde"),
        })
        self.releases = pd.DataFrame({
            "period": ["2024-01-01", "2024-01-01", "2024-02-01", "2024-01-01"],
            "available_at": pd.to_datetime([
                "2024-01-10T13:30:00Z", "2024-01-20T13:30:00Z",
                "2024-02-10T13:30:00Z", "2024-03-01T13:30:00Z",
            ]),
            "vintage_id": ["jan-v1", "jan-v2", "feb-v1", "jan-v3"],
            "value": [10.0, 11.0, 20.0, 12.0],
        }, index=[10, 20, 30, 40])

    def _join(self, decisions=None, releases=None):
        return join_latest_available_release(
            self.decisions if decisions is None else decisions,
            self.releases if releases is None else releases,
            decision_time="decision_time", observation_period="period",
            available_at="available_at", vintage_id="vintage_id", value="value",
            feature_name="macro_value",
        )

    def test_uses_latest_available_period_and_its_latest_vintage(self):
        result = self._join()
        self.assertEqual(result["row_id"].tolist(), list("abcde"))
        self.assertTrue(pd.isna(result.loc[0, "macro_value"]))
        self.assertEqual(result["macro_value__pit_status"].tolist(), [
            "NO_AVAILABLE_RELEASE", "AVAILABLE_AS_OF_DECISION", "AVAILABLE_AS_OF_DECISION",
            "AVAILABLE_AS_OF_DECISION", "AVAILABLE_AS_OF_DECISION",
        ])
        self.assertEqual(result["macro_value__vintage_id"].tolist(), [None, "jan-v1", "jan-v2", "feb-v1", "feb-v1"])
        self.assertEqual(result["macro_value"].tolist()[1:], [10.0, 11.0, 20.0, 20.0])
        self.assertEqual(result["macro_value__observation_period"].tolist()[3:], ["2024-02-01", "2024-02-01"])
        self.assertLessEqual(
            pd.Timestamp(result.loc[3, "macro_value__available_at"]),
            result.loc[3, "decision_time"],
        )

    def test_future_release_perturbation_cannot_change_earlier_join_results(self):
        before = self._join()
        changed = self.releases.copy()
        changed.loc[40, "value"] = 9999.0
        changed.loc[40, "available_at"] = pd.Timestamp("2024-04-01T13:30:00Z")
        after = self._join(releases=changed)
        columns = ["macro_value", "macro_value__observation_period", "macro_value__vintage_id",
                   "macro_value__available_at", "macro_value__pit_status"]
        pd.testing.assert_frame_equal(before.loc[:3, columns], after.loc[:3, columns])

    def test_unsorted_decisions_keep_input_row_alignment_and_never_use_late_releases(self):
        decisions = self.decisions.iloc[[4, 0, 3, 1, 2]].reset_index(drop=True)
        result = self._join(decisions=decisions)
        self.assertEqual(result["row_id"].tolist(), ["e", "a", "d", "b", "c"])
        self.assertEqual(result["macro_value__vintage_id"].tolist(), [
            "feb-v1", None, "feb-v1", "jan-v1", "jan-v2",
        ])
        available = pd.to_datetime(result["macro_value__available_at"], utc=True, errors="coerce")
        decisions_utc = pd.to_datetime(result["decision_time"], utc=True)
        matched = result["macro_value__pit_status"].eq("AVAILABLE_AS_OF_DECISION")
        self.assertTrue((available[matched] <= decisions_utc[matched]).all())

    def test_rejects_missing_or_naive_availability_timestamps(self):
        missing = self.releases.copy()
        missing.loc[10, "available_at"] = pd.NaT
        with self.assertRaisesRegex(ValueError, "available_at values must be nonempty"):
            self._join(releases=missing)
        naive = self.releases.copy()
        naive["available_at"] = naive["available_at"].dt.tz_localize(None)
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            self._join(releases=naive)

    def test_rejects_ambiguous_release_times_for_same_period(self):
        ambiguous = pd.concat([self.releases, self.releases.iloc[[0]]], ignore_index=True)
        ambiguous.loc[4, "vintage_id"] = "jan-other"
        with self.assertRaisesRegex(ValueError, "share an available_at timestamp"):
            self._join(releases=ambiguous)

    def test_empty_release_table_and_source_missing_values_stay_explicit(self):
        empty = self.releases.iloc[:0]
        result = self._join(releases=empty)
        self.assertTrue(result["macro_value"].isna().all())
        self.assertEqual(set(result["macro_value__pit_status"]), {"NO_AVAILABLE_RELEASE"})
        missing_value = self.releases.copy()
        missing_value.loc[20, "value"] = float("nan")
        result = self._join(releases=missing_value)
        self.assertEqual(result.loc[2, "macro_value__pit_status"], "AVAILABLE_VALUE_MISSING")
        self.assertTrue(pd.isna(result.loc[2, "macro_value"]))

    def test_rejects_mixed_release_identities(self):
        mixed = self.releases.copy()
        mixed["symbol"] = ["CPI", "CPI", "CPI", "DFF"]
        with self.assertRaisesRegex(ValueError, "one symbol per join"):
            self._join(releases=mixed)


if __name__ == "__main__":
    unittest.main()
