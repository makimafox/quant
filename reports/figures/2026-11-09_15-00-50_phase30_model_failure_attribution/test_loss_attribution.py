"""Integrity checks for descriptive Phase 30 loss-attribution outputs."""
import csv
import math
import unittest
from pathlib import Path

RUN=Path(__file__).resolve().parent

def read(name):
    with (RUN/name).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))

class LossAttributionIntegrityTests(unittest.TestCase):
    def test_horizon_distributions_reconcile(self):
        rows=read("paired_loss_distribution_by_horizon.csv")
        self.assertEqual([int(r["horizon"]) for r in rows],[1,5,20])
        for r in rows:
            n=int(r["n"])
            self.assertEqual(int(r["positive_count"])+int(r["zero_count"])+int(r["negative_count"]),n)
            total=float(r["positive_subtotal"])+float(r["negative_subtotal"])
            self.assertAlmostEqual(total,float(r["signed_total"]),places=10)
            self.assertAlmostEqual(total/n,float(r["mean_delta"]),places=12)
            self.assertLessEqual(float(r["top_positive_1pct_signed_share_of_net"]),float(r["top_positive_5pct_signed_share_of_net"]))
            self.assertLessEqual(float(r["top_abs_1pct_abs_share"]),float(r["top_abs_5pct_abs_share"]))

    def test_contributor_population_and_keys(self):
        rows=read("tail_contributions_by_horizon.csv")
        self.assertEqual(len(rows),2*(63+63+62))
        for r in rows:
            self.assertTrue(r["origin_date"] and r["target_end_date"])
            self.assertIn(r["selection"],["top_positive","top_absolute"])
            self.assertGreater(int(r["outer_fold"]),0)
            self.assertTrue(math.isfinite(float(r["delta_ridge_minus_ewma"])))

    def test_component_identity_all_rows(self):
        rows=read("qlike_component_decomposition.csv")
        self.assertEqual(len(rows),3727)
        self.assertLessEqual(max(abs(float(r["decomposition_residual"])) for r in rows),1e-12)
        for r in rows:
            component=float(r["log_forecast_ratio_component"])+float(r["realized_variance_inverse_forecast_component"])
            self.assertAlmostEqual(component,float(r["saved_delta_ridge_minus_ewma"]),places=11)

    def test_posthoc_sensitivity_is_labeled(self):
        rows=read("posthoc_sensitivity.csv")
        self.assertEqual(len(rows),6)
        for r in rows:
            self.assertIn("POST_HOC",r["interpretation"])
            self.assertLess(float(r["fixed_denominator_mean_after_zeroing_selected_contributions"]),float(r["baseline_mean_delta"]))

if __name__=="__main__": unittest.main()
