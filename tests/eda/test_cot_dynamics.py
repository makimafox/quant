import unittest

import numpy as np
import pandas as pd

from quant.eda.features.cot_dynamics import (
    AVAILABILITY_CLASS,
    build_cot_dynamics_features,
    feature_definitions,
)


def _reports(commodity="GOLD", long=None, short=None, spread=None, dates=None):
    long = long or [80, 70, 60]
    short = short or [40, 50, 60]
    spread = spread or [20, 30, 40]
    dates = dates or pd.date_range("2026-01-06", periods=len(long), freq="7D")
    return pd.DataFrame({
        "commodity": commodity,
        "report_date": dates,
        "noncomm_long": long,
        "noncomm_short": short,
        "noncomm_spread": spread,
        "source": "cftc",
        "ingested_at": "2026-11-13T00:00:00Z",
    })


class COTDynamicsTests(unittest.TestCase):
    def test_contract_is_native_descriptive_composition(self):
        definition = feature_definitions()[0]
        self.assertEqual(definition["dataset_id"], "public.cot_positioning")
        self.assertEqual(definition["availability_status"], AVAILABILITY_CLASS)
        self.assertEqual(definition["lookback"], 0)
        self.assertIn("noncomm_spread_t /", definition["formula"])

    def test_spread_share_formula_and_lineage(self):
        reports = _reports()
        reports.index = [11, 12, 13]
        result = build_cot_dynamics_features(reports)
        expected = np.array([20 / 140, 30 / 150, 40 / 160])
        np.testing.assert_allclose(result["cot_noncommercial_spread_share"], expected)
        self.assertEqual(result.index.tolist(), [11, 12, 13])
        self.assertEqual(result["commodity"].tolist(), ["GOLD"] * 3)
        self.assertEqual(result["source"].tolist(), ["cftc"] * 3)
        self.assertEqual(result["availability_status"].unique().tolist(), [AVAILABILITY_CLASS])

    def test_missing_component_and_zero_total_remain_missing(self):
        reports = _reports(long=[80, np.nan, 0], short=[40, 50, 0], spread=[20, 30, 0])
        result = build_cot_dynamics_features(reports)
        self.assertAlmostEqual(result.loc[0, "cot_noncommercial_spread_share"], 20 / 140)
        self.assertTrue(result.loc[1:, "cot_noncommercial_spread_share"].isna().all())

    def test_commodities_are_independent_and_future_reports_do_not_change_past(self):
        gold = _reports("GOLD")
        silver = _reports("SILVER", long=[10, 20, 30], short=[30, 20, 10], spread=[10, 10, 10])
        combined = pd.concat([gold, silver], ignore_index=True)
        result = build_cot_dynamics_features(combined)
        self.assertEqual(result.loc[0, "cot_noncommercial_spread_share"], 20 / 140)
        self.assertEqual(result.loc[3, "cot_noncommercial_spread_share"], 10 / 50)

        baseline = build_cot_dynamics_features(gold)
        changed = gold.copy()
        changed.loc[2, "noncomm_spread"] = 400
        revised = build_cot_dynamics_features(changed)
        pd.testing.assert_series_equal(
            baseline.loc[:1, "cot_noncommercial_spread_share"],
            revised.loc[:1, "cot_noncommercial_spread_share"],
        )

    def test_unsorted_or_duplicate_report_dates_and_negative_counts_fail(self):
        reports = _reports()
        with self.assertRaisesRegex(ValueError, "strictly increasing and unique"):
            build_cot_dynamics_features(reports.iloc[::-1].reset_index(drop=True))
        duplicate = reports.copy()
        duplicate.loc[2, "report_date"] = duplicate.loc[1, "report_date"]
        with self.assertRaisesRegex(ValueError, "strictly increasing and unique"):
            build_cot_dynamics_features(duplicate)
        negative = reports.copy()
        negative.loc[0, "noncomm_long"] = -1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            build_cot_dynamics_features(negative)


if __name__ == "__main__":
    unittest.main()
