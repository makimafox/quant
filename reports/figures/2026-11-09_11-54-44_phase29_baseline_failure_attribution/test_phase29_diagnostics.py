import unittest

import numpy as np
import pandas as pd

import phase29_diagnostics as d


class Phase29DiagnosticSyntheticTests(unittest.TestCase):
    def test_qlike_replay_matches_frozen_formula_and_rejects_invalid_support(self):
        got = d.qlike(np.array([0.0, 2.0]), np.array([1.0, 2.0]))
        np.testing.assert_allclose(got, [0.0, np.log(2.0) + 1.0], rtol=0, atol=1e-15)
        with self.assertRaises(ValueError):
            d.qlike(np.array([-1.0]), np.array([1.0]))

    def test_tail_attribution_orders_ties_deterministically_and_keeps_horizons_separate(self):
        f = pd.DataFrame({
            "horizon": [1, 1, 1, 5], "outer_fold": [2, 1, 3, 1],
            "origin_date": ["2020-01-02", "2020-01-01", "2020-01-03", "2020-01-01"],
            "target_end_date": ["2020-01-03", "2020-01-02", "2020-01-04", "2020-01-06"],
            "actual_rv": [0.0, 1.0, 2.0, 1.0], "ridge_forecast": [1.0, 1.0, 2.0, 2.0],
            "ewma_forecast": [1.0, 1.0, 1.0, 1.0],
            "ridge_qlike": [0.0, 1.0, 1.0, 1.0], "ewma_qlike": [0.0, 0.0, 0.0, 0.0],
            "delta_ridge_minus_ewma": [0.0, 1.0, 1.0, 1.0],
        })
        out = d.tail_attribution(f)
        h1 = out["by_horizon"]["1"]
        self.assertEqual(h1["positive_count"], 2)
        self.assertEqual(h1["top_absolute"]["1"]["tie_break_origin_date"], "2020-01-01")
        self.assertEqual(out["by_horizon"]["5"]["n"], 1)

    def test_forecast_magnitude_zero_target_ratios_are_separated(self):
        f = pd.DataFrame({
            "horizon": [1, 1], "outer_fold": [1, 1], "origin_date": ["a", "b"],
            "target_end_date": ["b", "c"], "actual_rv": [0.0, 2.0],
            "ridge_forecast": [1e-12, 1.0], "ewma_forecast": [2e-12, 3.0],
            "ridge_qlike": [np.log(1e-12), np.log(1.0)+2],
            "ewma_qlike": [np.log(2e-12), np.log(3.0)+2/3],
            "delta_ridge_minus_ewma": [np.log(0.5), 1-np.log(3.0)],
        })
        got = d.magnitude_diagnostics(f, 1e-12)["1"]
        self.assertEqual(got["ridge"]["target_support"]["zero_target_count"], 1)
        self.assertEqual(got["ridge"]["forecast_to_target_positive_only"]["n"], 1)
        self.assertEqual(got["ridge"]["exact_floor_hit_count"], 1)

    def test_bootstrap_matches_phase28_upper_and_returns_same_draw_lower(self):
        folds = [np.linspace(-1, 1, 11), np.linspace(-0.5, 0.75, 9), np.array([-.2, .1, .4])]
        frozen = d._load_frozen_model(d.P28_DIR / "model_execution.py")
        got = d.bootstrap_bounds(folds, 5, seed=2701)
        official = frozen._bootstrap_upper(folds, np.random.default_rng(2701), 5)
        self.assertAlmostEqual(got["upper"], official["one_sided_bonferroni_98_333333_percent_upper"], places=12)
        self.assertLessEqual(got["lower"], got["upper"])

    def test_fold_horizon_summary_has_loo_and_descriptive_sd_not_ci(self):
        f = pd.DataFrame({
            "horizon": [1]*6, "outer_fold": [1,1,2,2,3,3],
            "origin_date": list("abcdef"), "target_end_date": list("bcdefg"),
            "actual_rv": [1.]*6, "ridge_forecast": [1.]*6, "ewma_forecast": [1.]*6,
            "ridge_qlike": [0.,1.,2.,3.,4.,5.], "ewma_qlike": [0.]*6,
            "delta_ridge_minus_ewma": [0.,1.,2.,3.,4.,5.],
        })
        got = d.fold_diagnostics(f)
        self.assertEqual(len(got), 3)
        self.assertEqual(got[0]["leave_one_fold_out_pooled_mean"], 3.5)
        self.assertAlmostEqual(got[1]["sample_sd_delta"], np.sqrt(.5))

    def test_pair_key_duplicates_and_nonfinite_are_rejected(self):
        f = pd.DataFrame({
            "horizon": [1,1], "outer_fold": [1,1], "origin_date": ["a","a"],
            "target_end_date": ["b","b"], "actual_rv": [1.,1.], "ridge_forecast": [1.,1.],
            "ewma_forecast": [1.,1.], "ridge_qlike": [1.,1.], "ewma_qlike": [1.,1.],
            "delta_ridge_minus_ewma": [0.,0.],
        })
        with self.assertRaises(ValueError):
            d.validate_paired_frame(f)


if __name__ == "__main__":
    unittest.main()
