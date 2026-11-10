from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quant.eda.multisource_alignment import build_market_lag_scenarios


class MultiSourceAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.decisions = ["2024-01-04", "2024-01-05", "2024-01-08"]
        self.source_dates = ["2023-12-31", "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
        self.closes = [100.0, 101.0, 103.0, 102.0, 104.0]

    def _build(self, **kwargs):
        return build_market_lag_scenarios(
            kwargs.get("decision_dates", self.decisions),
            kwargs.get("source_dates", self.source_dates),
            kwargs.get("source_close", self.closes),
            source_id="silver",
            **{key: value for key, value in kwargs.items() if key not in {"decision_dates", "source_dates", "source_close"}},
        )

    def test_same_date_observation_is_excluded(self):
        result = self._build(lags=(1,))
        self.assertEqual(result[1].loc[0, "source_observation_date"], "2024-01-03")
        self.assertAlmostEqual(result[1].loc[0, "source_log_return"], np.log(102.0 / 103.0))

    def test_lags_select_first_second_and_third_prior_source_returns(self):
        result = self._build(lags=(1, 2, 3))
        expected_dates = {1: "2024-01-03", 2: "2024-01-02", 3: "2024-01-01"}
        for lag, expected in expected_dates.items():
            self.assertEqual(result[lag].loc[0, "source_observation_date"], expected)

    def test_stale_kth_prior_observation_is_missing_without_fallback(self):
        result = self._build(decision_dates=["2024-01-10"], lags=(1, 2))
        self.assertEqual(result[1].loc[0, "availability_status"], "MISSING_STALE")
        self.assertTrue(pd.isna(result[1].loc[0, "source_log_return"]))

    def test_rejects_malformed_duplicate_and_unsorted_dates(self):
        for dates in (["2024-01-01T00:00:00", "2024-01-02"],
                      ["2024-01-01", "2024-01-01"], ["2024-01-02", "2024-01-01"]):
            with self.subTest(dates=dates), self.assertRaises(ValueError):
                self._build(source_dates=dates, source_close=[100.0] * len(dates))

    def test_future_source_perturbations_do_not_change_earlier_decisions(self):
        before = self._build(lags=(1, 2, 3))
        changed = list(self.closes)
        changed[-1] = 10000.0
        after = self._build(source_close=changed, lags=(1, 2, 3))
        for lag in before:
            pd.testing.assert_frame_equal(before[lag].iloc[:1], after[lag].iloc[:1])

    def test_matching_values_are_explicitly_assumed_and_metadata_records_clock_limits(self):
        frame = self._build(lags=(1,))[1]
        self.assertTrue(frame.loc[0, "availability_status"] == "ASSUMED_AVAILABILITY")
        self.assertEqual(frame.loc[0, "actual_known_at"], "UNKNOWN")
        self.assertEqual(frame.attrs["scenario_metadata"]["interpolation"], "NONE")

    def test_missing_oldest_lag_and_bad_prices_fail_safely(self):
        early = self._build(decision_dates=["2023-12-31"], lags=(3,))[3]
        self.assertEqual(early.loc[0, "availability_status"], "MISSING_NO_PRIOR_OBSERVATION")
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            self._build(source_close=[100.0, 0.0, 103.0, 102.0, 104.0])


if __name__ == "__main__":
    unittest.main()
