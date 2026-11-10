"""Synthetic-only contract checks for the Phase 19.3 runner."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quant.eda.phase19_3_real_evolution import _local_folds, prepare
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF


def _fixture(n: int = 650) -> pd.DataFrame:
    rng = np.random.default_rng(193)
    dates = pd.bdate_range("2019-01-01", periods=n)
    close = 1800 * np.exp(np.cumsum(rng.normal(0, .006, n)))
    opened = close * np.exp(rng.normal(0, .002, n))
    return pd.DataFrame({
        "trade_date": dates,
        "open": opened,
        "high": np.maximum(opened, close) * 1.004,
        "low": np.minimum(opened, close) * .996,
        "close": close,
    })


class Phase193RunnerTests(unittest.TestCase):
    def test_target_uses_only_returns_after_origin_and_purges_intervals(self):
        bars = _fixture()
        prepared = prepare(bars)
        close = prepared["close"]
        target = prepared["target"][5]
        expected = np.square(np.diff(np.log(close[10:16]))).sum()
        self.assertAlmostEqual(float(target[10]), float(expected), places=15)
        self.assertTrue(np.isnan(target[-1]))
        nested = prepared["nested"][5]
        ids = prepared["eligible"][5]
        dates = prepared["dates"]
        ends = dates.take(ids + 5)
        for fold in nested.outer_folds:
            eval_start = dates[ids[min(fold.evaluation_indices)]]
            self.assertTrue(all(ends[index] < eval_start for index in fold.train_indices))

    def test_inner_fold_indices_are_mapped_to_outer_train_local_rows(self):
        train = np.array([2, 4, 6, 8, 10])
        class Fold:
            train_indices = (2, 4, 6)
            evaluation_indices = (8, 10)
        mapped = _local_folds([Fold()], train)
        self.assertEqual(mapped, [([0, 1, 2], [3, 4])])


if __name__ == "__main__":
    unittest.main()
