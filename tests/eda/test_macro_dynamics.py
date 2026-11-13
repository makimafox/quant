import unittest

import numpy as np
import pandas as pd

from quant.eda.features.macro_dynamics import (
    AVAILABILITY_CLASS,
    build_macro_dynamics_features,
    feature_definitions,
)


def _macro(series="DFF", values=None, dates=None):
    values = values or [1.0, 2.0, 4.0, 7.0, 11.0]
    if dates is None:
        dates = pd.date_range("2026-01-01", periods=len(values), freq="D")
    return pd.DataFrame({
        "series_id": series,
        "obs_date": dates,
        "source_obs_date": dates,
        "value": values,
        "value_status": ["source_missing" if pd.isna(v) else "observed" for v in values],
        "source": "fred",
        "ingested_at": "2026-11-13T00:00:00Z",
    })


class MacroDynamicsTests(unittest.TestCase):
    def test_feature_contracts_are_native_and_descriptive(self):
        definitions = feature_definitions(window=2)
        self.assertEqual(len(definitions), 3)
        self.assertTrue(all(item["availability_status"] == AVAILABILITY_CLASS for item in definitions))
        self.assertTrue(all(item["dataset_id"] == "public.macro_indicators" for item in definitions))

    def test_acceleration_and_trailing_direction_and_dispersion_formulas(self):
        result = build_macro_dynamics_features(_macro(), window=2)
        self.assertTrue(np.isnan(result.loc[0, "macro_change_acceleration"]))
        np.testing.assert_allclose(result.loc[2:, "macro_change_acceleration"], [1.0, 1.0, 1.0])
        direction = result["macro_change_directional_balance_2"]
        self.assertTrue(direction.iloc[:2].isna().all())
        np.testing.assert_allclose(direction.iloc[2:], [1.0, 1.0, 1.0])
        dispersion = result["macro_change_volatility_2"]
        self.assertTrue(dispersion.iloc[:2].isna().all())
        np.testing.assert_allclose(dispersion.iloc[2:], [0.5, 0.5, 0.5])

    def test_cpi_change_acceleration_requires_consecutive_months(self):
        continuous_dates = pd.date_range("2026-01-01", periods=4, freq="MS")
        continuous = build_macro_dynamics_features(
            _macro("CPIAUCSL", [100, 110, 121, 133.1], continuous_dates), window=1
        )
        self.assertTrue(np.isnan(continuous.loc[1, "macro_change_acceleration"]))
        self.assertAlmostEqual(continuous.loc[2, "macro_change_acceleration"], 0.0, places=12)

        gap_dates = pd.to_datetime(["2026-01-01", "2026-02-01", "2026-04-01", "2026-05-01"])
        gap = build_macro_dynamics_features(
            _macro("CPIAUCSL", [100, 110, 121, 133.1], gap_dates), window=1
        )
        self.assertTrue(gap.loc[2:3, "macro_change_acceleration"].isna().all())

    def test_source_null_invalidates_adjacent_differences_and_full_windows(self):
        data = _macro(values=[1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
        result = build_macro_dynamics_features(data, window=2)
        self.assertTrue(result.loc[2:4, "macro_change_acceleration"].isna().all())
        self.assertTrue(result.loc[2:4, "macro_change_directional_balance_2"].isna().all())
        self.assertAlmostEqual(result.loc[5, "macro_change_directional_balance_2"], 1.0)

    def test_series_are_isolated_and_future_values_do_not_change_past(self):
        first = _macro("DFF", [1.0, 2.0, 4.0, 7.0])
        second = _macro("DFII10", [10.0, 8.0, 5.0, 1.0])
        both = pd.concat([first, second], ignore_index=True)
        combined = build_macro_dynamics_features(both, window=2)
        self.assertEqual(combined.loc[3, "macro_change_acceleration"], 1.0)
        self.assertEqual(combined.loc[7, "macro_change_acceleration"], -1.0)

        baseline = build_macro_dynamics_features(first, window=2)
        revised_future = first.copy()
        revised_future.loc[3, "value"] = 70.0
        changed = build_macro_dynamics_features(revised_future, window=2)
        pd.testing.assert_series_equal(
            baseline.loc[:2, "macro_change_acceleration"],
            changed.loc[:2, "macro_change_acceleration"],
        )

    def test_rejects_unsorted_dates_and_mislabelled_source_date(self):
        unsorted = _macro().iloc[::-1].reset_index(drop=True)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            build_macro_dynamics_features(unsorted, window=2)
        wrong_source_date = _macro()
        wrong_source_date.loc[0, "source_obs_date"] += pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "source_obs_date"):
            build_macro_dynamics_features(wrong_source_date, window=2)


if __name__ == "__main__":
    unittest.main()
