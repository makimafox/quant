from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quant.eda.target_diagnostics import build_forward_log_returns, diagnose_targets


class TargetDiagnosticsTests(unittest.TestCase):
    def test_forward_horizons_are_origin_aligned_and_tail_missing(self):
        close = [100., 110., 121., 100., 80.]
        labels = pd.date_range("2024-01-01", periods=5, freq="D").strftime("%Y-%m-%d")
        got = build_forward_log_returns(close, (1, 2), labels)
        self.assertAlmostEqual(got.iloc[0].h1, np.log(110 / 100))
        self.assertAlmostEqual(got.iloc[0].h2, np.log(121 / 100))
        self.assertAlmostEqual(got.iloc[1].h1, np.log(121 / 110))
        self.assertTrue(got.h1.iloc[-1:].isna().all())
        self.assertTrue(got.h2.iloc[-2:].isna().all())

    def test_diagnostics_report_overlap_tail_and_descriptive_only(self):
        close = np.exp(np.arange(30) * .001 + np.sin(np.arange(30)) * .01) * 2000
        dates = pd.date_range("2024-01-01", periods=len(close), freq="D").strftime("%Y-%m-%d")
        report = diagnose_targets(close, dates, rolling_window=3)
        self.assertEqual(report["horizons"]["h5"]["observations"], 25)
        self.assertEqual(report["horizons"]["h20"]["missing"], 20)
        self.assertTrue(report["horizons"]["h20"]["overlap"]["adjacent_labels_share_increment_intervals"])
        self.assertEqual(report["horizons"]["h1"]["overlap"]["shared_increments_for_adjacent_labels"], 0)
        self.assertIn("DESCRIPTIVE_ONLY", report["horizons"]["h1"]["claims"])
        self.assertFalse(report["observation_labels_are_clocks"])

    def test_rejects_naive_timestamp_clocks_and_bad_chronology(self):
        close = [1., 2., 3.]
        with self.assertRaisesRegex(ValueError, "naive datetime"):
            build_forward_log_returns(close, (1,), pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"]))
        with self.assertRaisesRegex(ValueError, "UTC offset"):
            build_forward_log_returns(close, (1,), ["2024-01-01T00:00:00", "2024-01-02T00:00:00", "2024-01-03T00:00:00"])
        with self.assertRaisesRegex(ValueError, "decision_times must be timezone-aware"):
            diagnose_targets(close, decision_times=["2024-01-01", "2024-01-02", "2024-01-03"])
        with self.assertRaisesRegex(ValueError, "unique and strictly chronological"):
            build_forward_log_returns(close, (1,), ["2024-01-01", "2024-01-01", "2024-01-03"])

    def test_future_price_perturbation_cannot_relabel_earlier_volatility_regimes(self):
        rng = np.random.default_rng(7)
        close = 2000 * np.exp(np.cumsum(rng.normal(0, .01, 100)))
        dates = pd.date_range("2024-01-01", periods=len(close), freq="D").strftime("%Y-%m-%d")
        changed = close.copy()
        changed[65:] *= np.exp(np.linspace(0, 1.5, len(changed) - 65))
        before = diagnose_targets(close, dates, rolling_window=5, feature_warmup_rows=0,
                                  frozen_split_purge_rows=0, previously_inspected_tail_rows=0)
        after = diagnose_targets(changed, dates, rolling_window=5, feature_warmup_rows=0,
                                 frozen_split_purge_rows=0, previously_inspected_tail_rows=0)
        first_labels = before["horizons"]["h1"]["past_scale_regimes"]["labels"]
        changed_labels = after["horizons"]["h1"]["past_scale_regimes"]["labels"]
        cutoff = dates[64]
        self.assertEqual({k: v for k, v in first_labels.items() if k <= cutoff},
                         {k: v for k, v in changed_labels.items() if k <= cutoff})
        self.assertIn("strictly before t", before["horizons"]["h1"]["past_scale_regimes"]["threshold_method"])

    def test_stationarity_checks_label_adaptive_results_and_skip_short_or_constant_series(self):
        dates = pd.date_range("2024-01-01", periods=12, freq="D").strftime("%Y-%m-%d")
        short = diagnose_targets(np.exp(np.arange(12) * .01), dates, horizons=(1,),
                                 feature_warmup_rows=0, frozen_split_purge_rows=0,
                                 previously_inspected_tail_rows=0)
        short_check = short["horizons"]["h1"]["stationarity_and_drift"]["full_history"]
        self.assertEqual(short_check["classification"], "DESCRIPTIVE_ONLY_ADAPTIVE_EXPLORATORY")
        self.assertEqual(short_check["stationarity_tests"]["status"], "SKIPPED")
        self.assertIn("fewer than 20", short_check["stationarity_tests"]["reason"])

        constant = diagnose_targets(np.ones(30), pd.date_range("2024-01-01", periods=30, freq="D").strftime("%Y-%m-%d"),
                                    horizons=(1,), feature_warmup_rows=0, frozen_split_purge_rows=0,
                                    previously_inspected_tail_rows=0)
        constant_check = constant["horizons"]["h1"]["stationarity_and_drift"]["full_history"]
        self.assertEqual(constant_check["stationarity_tests"]["status"], "SKIPPED")
        self.assertEqual(constant_check["stationarity_tests"]["reason"], "constant or nonfinite target series")


if __name__ == "__main__":
    unittest.main()
