import unittest

import numpy as np
import pandas as pd

from quant.eda.phase20_research_reset import _calendar_gap_histogram, _summary, _targets
from quant.eda.target_research import build_targets


class Phase20ResearchResetTests(unittest.TestCase):
    def test_aggregate_summary_is_deterministic_and_counts_nonfinite(self):
        values = np.array([1.0, 2.0, 3.0, 100.0, np.nan])
        first = _summary(values)
        second = _summary(values.copy())
        self.assertEqual(first, second)
        self.assertEqual(first["n_finite"], 4)
        self.assertEqual(first["n_nonfinite"], 1)
        self.assertGreater(first["absolute_top_5pct_share"], 0.9)

    def test_targets_reject_nonchronological_or_duplicate_dates(self):
        values = pd.Series([10.0, 11.0, 12.0], index=pd.to_datetime(["2020-01-02", "2020-01-01", "2020-01-03"], utc=True))
        with self.assertRaises(ValueError):
            build_targets(values, (1,))
        values = pd.Series([10.0, 11.0, 12.0], index=pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-03"], utc=True))
        with self.assertRaises(ValueError):
            build_targets(values, (1,))

    def test_future_target_labels_at_or_after_cutoff_are_excluded(self):
        dates = pd.date_range("2024-11-15", periods=25, freq="D", tz="UTC")
        frame = pd.DataFrame({"trade_date": dates, "close": np.linspace(2000.0, 2007.0, len(dates))})
        result = _targets(frame, "frozen-hash")
        self.assertEqual(result["horizons"]["1"]["available_labels_with_end_before_cutoff"], 4)
        self.assertEqual(result["horizons"]["5"]["available_labels_with_end_before_cutoff"], 0)
        self.assertEqual(result["horizons"]["20"]["available_labels_with_end_before_cutoff"], 0)
        self.assertTrue(result["adaptive_reuse"])
        self.assertIn("NO_SEALED_PROTECTED_HOLDOUT", result["holdout_status"])

    def test_summary_is_not_computable_from_empty_or_all_missing_input(self):
        self.assertEqual(_summary([]), {"n_finite": 0, "n_nonfinite": 0})
        self.assertEqual(_summary([np.nan, np.inf])["n_finite"], 0)

    def test_calendar_spacing_is_aggregate_and_does_not_infer_market_sessions(self):
        dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05"], utc=True))
        self.assertEqual(_calendar_gap_histogram(dates), {"1": 1, "3": 1})


if __name__ == "__main__":
    unittest.main()
