import unittest

import numpy as np
import pandas as pd

from quant.eda.phase15_2_qlike_audit import qlike_row_losses, validate_prediction_alignment


class QlikeRowLossTests(unittest.TestCase):
    def test_reference_formula_handles_zero_target_and_floors_zero_forecast(self):
        losses = qlike_row_losses([0.0, 0.04, 0.01], [0.0, 0.02, 0.01], floor=1e-8)
        expected = np.array([-18.420680743952367, -1.912023005428146, -3.605170185988091])
        np.testing.assert_allclose(losses, expected, rtol=0, atol=1e-14)

    def test_reference_formula_rejects_invalid_shapes_values_and_floor(self):
        for actual, forecast, floor in (
            ([0.1, 0.2], [0.1], 1e-12),
            ([], [], 1e-12),
            ([0.1], [-0.1], 1e-12),
            ([-0.1], [0.1], 1e-12),
            ([np.nan], [0.1], 1e-12),
            ([0.1], [np.inf], 1e-12),
            ([0.1], [0.1], 0.0),
        ):
            with self.subTest(actual=actual, forecast=forecast, floor=floor):
                with self.assertRaises(ValueError):
                    qlike_row_losses(actual, forecast, floor=floor)


class PredictionAlignmentTests(unittest.TestCase):
    @staticmethod
    def frame(rows):
        return pd.DataFrame(rows, columns=[
            "horizon", "fold", "origin_date", "target_end_date", "actual_variance",
        ])

    def test_aligns_out_of_order_rows_on_full_key_and_preserves_values(self):
        ridge = self.frame([
            (5, 2, "2020-01-06", "2020-01-13", 0.04),
            (1, 1, "2020-01-01", "2020-01-02", 0.01),
        ])
        baseline = self.frame([
            (1, 1, "2020-01-01", "2020-01-02", 0.01),
            (5, 2, "2020-01-06", "2020-01-13", 0.04),
        ])
        paired = validate_prediction_alignment(ridge, baseline)
        self.assertEqual(len(paired), 2)
        self.assertEqual(list(paired.horizon), [1, 5])
        self.assertEqual(list(paired.origin_date), ["2020-01-01", "2020-01-06"])
        np.testing.assert_array_equal(paired.actual_variance.to_numpy(), [0.01, 0.04])

    def test_rejects_duplicate_keys(self):
        duplicate = self.frame([
            (1, 1, "2020-01-01", "2020-01-02", 0.01),
            (1, 1, "2020-01-01", "2020-01-02", 0.01),
        ])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_prediction_alignment(duplicate, duplicate)

    def test_rejects_unmatched_full_keys(self):
        ridge = self.frame([(1, 1, "2020-01-01", "2020-01-02", 0.01)])
        baseline = self.frame([(1, 1, "2020-01-01", "2020-01-03", 0.01)])
        with self.assertRaisesRegex(ValueError, "keys differ"):
            validate_prediction_alignment(ridge, baseline)

    def test_rejects_target_mismatch_beyond_tolerance(self):
        ridge = self.frame([(1, 1, "2020-01-01", "2020-01-02", 0.01)])
        baseline = self.frame([(1, 1, "2020-01-01", "2020-01-02", 0.010001)])
        with self.assertRaisesRegex(ValueError, "target values differ"):
            validate_prediction_alignment(ridge, baseline)

    def test_accepts_roundoff_sized_target_difference(self):
        ridge = self.frame([(1, 1, "2020-01-01", "2020-01-02", 0.01)])
        baseline = self.frame([(1, 1, "2020-01-01", "2020-01-02", 0.01 + 5e-16)])
        paired = validate_prediction_alignment(ridge, baseline)
        self.assertEqual(len(paired), 1)


if __name__ == "__main__":
    unittest.main()
