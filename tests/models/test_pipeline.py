import unittest

import numpy as np
import pandas as pd

from quant.features.gold import GOLD_FEATURE_COLUMNS
from quant.models.gold_dataset import (
    build_model_feature_matrix,
    chronological_fit_tuning_indices,
)


class GoldModelPipelineTest(unittest.TestCase):
    def test_combines_all_feature_groups_and_lags_each_input_one_gold_row(self):
        dates = pd.date_range("2024-01-01", periods=6, freq="D")
        gold = pd.DataFrame({"trade_date": dates})
        for offset, feature in enumerate(GOLD_FEATURE_COLUMNS):
            gold[feature] = np.arange(len(dates), dtype=float) + offset
        silver = pd.DataFrame({"trade_date": dates, "silver_sample": np.arange(6) + 100.0})
        market = pd.DataFrame({"trade_date": dates, "market_sample": np.arange(6) + 200.0})

        aligned_dates, matrix = build_model_feature_matrix(gold, silver, market)

        self.assertEqual(aligned_dates.tolist(), list(dates))
        self.assertTrue(matrix.iloc[0].isna().all())
        self.assertEqual(len(matrix.columns), len(GOLD_FEATURE_COLUMNS) + 2)
        self.assertEqual(matrix.loc[1, GOLD_FEATURE_COLUMNS[0]], gold.loc[0, GOLD_FEATURE_COLUMNS[0]])
        self.assertEqual(matrix.loc[1, "silver_silver_sample"], 100.0)
        self.assertEqual(matrix.loc[1, "market_market_sample"], 200.0)

        changed_gold = gold.copy()
        changed_silver = silver.copy()
        changed_market = market.copy()
        changed_gold.loc[3, GOLD_FEATURE_COLUMNS[0]] += 1000
        changed_silver.loc[3, "silver_sample"] += 1000
        changed_market.loc[3, "market_sample"] += 1000
        _, changed_matrix = build_model_feature_matrix(changed_gold, changed_silver, changed_market)
        pd.testing.assert_frame_equal(matrix.iloc[:4], changed_matrix.iloc[:4])
        self.assertNotEqual(matrix.loc[4, GOLD_FEATURE_COLUMNS[0]], changed_matrix.loc[4, GOLD_FEATURE_COLUMNS[0]])

    def test_inner_validation_is_later_in_time_and_horizon_purged(self):
        fit, tuning, purged = chronological_fit_tuning_indices(
            np.arange(2063), horizon=1
        )

        self.assertEqual((len(fit), len(purged), len(tuning)), (1649, 1, 413))
        self.assertLess(fit[-1] + 1, tuning[0])
        self.assertEqual(purged.tolist(), [1649])


if __name__ == "__main__":
    unittest.main()
