import unittest

import pandas as pd

from quant.eda.validation import create_purged_walk_forward_splits, holm_adjust


class ChronologicalValidationTests(unittest.TestCase):
    def setUp(self):
        self.decisions = pd.date_range("2024-01-01", periods=12, freq="D", tz="UTC")

    def test_expanding_folds_are_ordered_and_purge_overlapping_labels(self):
        ends = self.decisions + pd.Timedelta(days=1)
        folds = create_purged_walk_forward_splits(
            self.decisions, ends, n_splits=2, min_train_size=6,
        )
        first = folds[0]
        self.assertEqual(first.validation_indices, (6, 7, 8))
        self.assertEqual(first.purged_indices, (5,))
        self.assertEqual(first.train_indices, (0, 1, 2, 3, 4))
        self.assertTrue(max(first.train_indices) < min(first.validation_indices))
        self.assertEqual(folds[1].validation_indices, (9, 10, 11))
        self.assertGreater(len(folds[1].train_indices), len(first.train_indices))

    def test_embargo_removes_recent_training_origins_after_label_purge(self):
        ends = self.decisions.copy()
        folds = create_purged_walk_forward_splits(
            self.decisions, ends, n_splits=1, min_train_size=8, embargo_observations=2,
        )
        self.assertEqual(folds[0].embargoed_indices, (6, 7))
        self.assertEqual(folds[0].train_indices, tuple(range(6)))
        self.assertEqual(folds[0].purged_indices, ())

    def test_rejects_unsorted_or_invalid_intervals(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            create_purged_walk_forward_splits(self.decisions[::-1], self.decisions[::-1], min_train_size=6)
        invalid_ends = self.decisions - pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "at or after"):
            create_purged_walk_forward_splits(self.decisions, invalid_ends, min_train_size=6)

    def test_rejects_missing_timezone_or_unparsable_timestamps(self):
        with self.assertRaises(ValueError):
            create_purged_walk_forward_splits(
                ["not-a-time"] * 12, ["not-a-time"] * 12, min_train_size=6,
            )
        naive = pd.date_range("2024-01-01", periods=12, freq="D")
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            create_purged_walk_forward_splits(naive, naive, min_train_size=6)

    def test_holm_adjustment_preserves_order_and_monotonic_rank(self):
        self.assertEqual(holm_adjust([0.01, 0.04, 0.03]), (0.03, 0.06, 0.06))
        self.assertEqual(holm_adjust([]), ())
        with self.assertRaises(ValueError):
            holm_adjust([0.01, 1.2])


if __name__ == "__main__":
    unittest.main()
