import unittest

import numpy as np
import pandas as pd

from quant.eda.phase11_run import _bootstrap_improvement, _correlation_prune, _holm, _ic_diagnostic


class Phase11RunHelperTests(unittest.TestCase):
    def test_holm_adjustment_preserves_family_and_step_down_monotonicity(self):
        adjusted = _holm([0.01, 0.04, 1.0, 0.03])
        self.assertEqual(adjusted, [0.04, 0.09, 1.0, 0.09])
        ordered = sorted(zip([0.01, 0.04, 1.0, 0.03], adjusted))
        self.assertEqual([row[1] for row in ordered], sorted(row[1] for row in ordered))
        self.assertEqual(_holm([1.0, 1.0]), [1.0, 1.0])

    def test_redundancy_uses_training_rows_only(self):
        train = np.arange(10, dtype=float)
        evaluation = np.arange(10, 20, dtype=float)
        base_values = np.concatenate([train, evaluation])
        candidate_values = np.concatenate([np.sin(train), evaluation * 100])
        base = pd.DataFrame({"parent": base_values})
        candidate = pd.Series(candidate_values)
        result = _correlation_prune(candidate, base, np.arange(10))
        self.assertFalse(result["redundant"])
        self.assertLess(abs(result["correlations"]["parent"]), 0.95)

    def test_paired_block_bootstrap_is_seeded_and_fold_bounded(self):
        actual = np.array([0.0, 1.0, -1.0, 10.0, 12.0, 8.0])
        candidate = np.array([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
        reference = np.zeros(6)
        segments = [np.array([0, 1, 2]), np.array([3, 4, 5])]
        first = _bootstrap_improvement(actual, candidate, reference, segments,
                                       block_length=2, seed=17, replicates=80)
        second = _bootstrap_improvement(actual, candidate, reference, segments,
                                        block_length=2, seed=17, replicates=80)
        self.assertEqual(first, second)
        self.assertEqual(first["replicates"], 80)
        self.assertTrue(first["lower_95"] <= first["upper_95"])

    def test_information_coefficient_is_descriptive_and_handles_constants(self):
        result = _ic_diagnostic(np.arange(10, dtype=float), np.arange(10, dtype=float))
        self.assertEqual(result["n"], 10)
        self.assertAlmostEqual(result["pearson_ic"], 1.0)
        self.assertAlmostEqual(result["rank_ic"], 1.0)
        self.assertIn("no inferential claim", result["interpretation"])
        constant = _ic_diagnostic(np.ones(5), np.arange(5, dtype=float))
        self.assertIsNone(constant["pearson_ic"])


if __name__ == "__main__":
    unittest.main()
