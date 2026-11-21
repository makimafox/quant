import unittest

import pandas as pd

from quant.models.diagnostics import audit_prediction_alignment


class GoldDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.metadata = pd.DataFrame({
            "observation_date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "feature_observation_date": ["2023-12-31", "2024-01-01", "2024-01-02", "2024-01-03"],
            "origin_gold_close": [100.0, 101.0, 99.0, 102.0],
        })
        self.predictions = pd.DataFrame([{
            "horizon": 1, "row_index": 1, "origin_gold_timestamp": "2024-01-02",
            "feature_observation_timestamp": "2024-01-01",
            "target_end_timestamp": "2024-01-03", "origin_gold_close": 101.0,
            "actual_future_gold_close": 99.0,
        }])

    def test_alignment_audit_accepts_correct_prior_feature_and_horizon(self):
        results = audit_prediction_alignment(self.predictions, self.metadata, horizons=(1,))
        self.assertTrue(all(row["status"] != "FAILED" for row in results))
        self.assertEqual(sum(row["status"] == "VERIFIED" for row in results), 5)

    def test_alignment_audit_detects_future_feature_timestamp(self):
        bad = self.predictions.copy()
        bad.loc[0, "feature_observation_timestamp"] = "2024-01-02"
        results = audit_prediction_alignment(bad, self.metadata, horizons=(1,))
        failed = {row["check"] for row in results if row["status"] == "FAILED"}
        self.assertIn("feature_timestamp_is_prior_observation", failed)

    def test_alignment_audit_detects_wrong_target_price(self):
        bad = self.predictions.copy()
        bad.loc[0, "actual_future_gold_close"] = 101.0
        results = audit_prediction_alignment(bad, self.metadata, horizons=(1,))
        failed = {row["check"] for row in results if row["status"] == "FAILED"}
        self.assertIn("actual_future_close_matches_dataset", failed)


if __name__ == "__main__":
    unittest.main()
