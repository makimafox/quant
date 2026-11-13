import unittest

import numpy as np
import pandas as pd

from quant.eda.features.macro_cot_features import (
    AVAILABILITY_CLASS,
    FEATURE_DEFINITIONS,
    build_cot_features,
    build_macro_features,
)


class MacroCotFeatureTests(unittest.TestCase):
    def test_macro_native_changes_preserve_grid_and_do_not_bridge_nulls_or_cpi_gaps(self):
        rows = pd.DataFrame({
            "series_id": ["DFF"] * 4 + ["CPIAUCSL"] * 5,
            "obs_date": pd.to_datetime([
                "2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06",
                "2026-01-01", "2026-02-01", "2026-04-01", "2026-05-01", "2026-06-01",
            ]),
            "source_obs_date": pd.to_datetime([
                "2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06",
                "2026-01-01", "2026-02-01", "2026-04-01", "2026-05-01", "2026-06-01",
            ]),
            "value": [5.0, 5.25, np.nan, 5.5, 100.0, 101.0, 104.0, 105.2, 105.2],
            "value_status": ["observed", "observed", "source_missing", "observed"] + ["observed"] * 5,
            "source": ["fred"] * 9,
            "ingested_at": ["batch-time"] * 9,
        }, index=[11, 12, 13, 14, 21, 22, 23, 24, 25])
        result = build_macro_features(rows)
        self.assertEqual(result.index.tolist(), rows.index.tolist())
        self.assertEqual(result["dataset_id"].unique().tolist(), ["public.macro_indicators"])
        self.assertEqual(result.loc[12, "macro_native_change"], 0.25)
        self.assertTrue(pd.isna(result.loc[13, "macro_native_change"]))
        self.assertTrue(pd.isna(result.loc[14, "macro_native_change"]))
        self.assertAlmostEqual(result.loc[22, "macro_native_change"], 0.01)
        self.assertTrue(pd.isna(result.loc[23, "macro_native_change"]))  # skipped March; no bridging
        self.assertAlmostEqual(result.loc[24, "macro_native_change"], 105.2 / 104.0 - 1.0)
        self.assertEqual(result.loc[25, "macro_native_change"], 0.0)
        self.assertTrue(result["availability_class"].eq(AVAILABILITY_CLASS).all())

    def test_cot_native_change_share_and_zero_denominator_policy(self):
        rows = pd.DataFrame({
            "commodity": ["GOLD"] * 4,
            "report_date": pd.to_datetime(["2026-01-06", "2026-01-13", "2026-01-20", "2026-01-27"]),
            "net_speculative_position": [20.0, 30.0, np.nan, -10.0],
            "open_interest": [100.0, 0.0, 100.0, 200.0],
            "source": ["cftc"] * 4,
            "ingested_at": ["batch-time"] * 4,
        })
        result = build_cot_features(rows)
        self.assertTrue(pd.isna(result.loc[0, "cot_net_position_change"]))
        self.assertEqual(result.loc[1, "cot_net_position_change"], 10.0)
        self.assertTrue(pd.isna(result.loc[2, "cot_net_position_change"]))
        self.assertTrue(pd.isna(result.loc[3, "cot_net_position_change"]))
        self.assertEqual(result.loc[0, "cot_net_position_share"], 0.2)
        self.assertTrue(pd.isna(result.loc[1, "cot_net_position_share"]))
        self.assertTrue(pd.isna(result.loc[2, "cot_net_position_share"]))
        self.assertEqual(result.loc[3, "cot_net_position_share"], -0.05)
        self.assertTrue(result["availability_class"].eq(AVAILABILITY_CLASS).all())

    def test_invalid_native_order_duplicates_status_and_unknown_series_fail_closed(self):
        macro = pd.DataFrame({
            "series_id": ["DFF", "DFF"],
            "obs_date": pd.to_datetime(["2026-01-02", "2026-01-01"]),
            "source_obs_date": pd.to_datetime(["2026-01-02", "2026-01-01"]),
            "value": [5.0, 4.0],
            "value_status": ["observed", "observed"],
            "source": ["fred", "fred"],
            "ingested_at": ["batch", "batch"],
        })
        with self.assertRaisesRegex(ValueError, "chronological"):
            build_macro_features(macro)
        duplicate = macro.iloc[::-1].copy()
        duplicate.loc[duplicate.index[1], "obs_date"] = duplicate.iloc[0]["obs_date"]
        duplicate.loc[duplicate.index[1], "source_obs_date"] = duplicate.iloc[0]["obs_date"]
        with self.assertRaisesRegex(ValueError, "unique"):
            build_macro_features(duplicate)
        bad_status = macro.iloc[::-1].copy()
        bad_status.iloc[0, bad_status.columns.get_loc("value_status")] = "source_missing"
        with self.assertRaisesRegex(ValueError, "value_status"):
            build_macro_features(bad_status)
        unknown = macro.iloc[::-1].copy()
        unknown.loc[:, "series_id"] = "OTHER"
        with self.assertRaisesRegex(ValueError, "unsupported macro"):
            build_macro_features(unknown)

    def test_cot_rejects_unsorted_duplicate_dates_and_invalid_values(self):
        rows = pd.DataFrame({
            "commodity": ["GOLD", "GOLD"],
            "report_date": pd.to_datetime(["2026-01-13", "2026-01-06"]),
            "net_speculative_position": [1.0, 2.0],
            "open_interest": [10.0, 10.0],
            "source": ["cftc"] * 2,
            "ingested_at": ["batch"] * 2,
        })
        with self.assertRaisesRegex(ValueError, "chronological"):
            build_cot_features(rows)
        rows = rows.iloc[::-1].copy()
        rows.loc[rows.index[1], "report_date"] = rows.iloc[0]["report_date"]
        with self.assertRaisesRegex(ValueError, "unique"):
            build_cot_features(rows)
        rows.loc[rows.index[1], "report_date"] = pd.Timestamp("2026-01-13")
        rows["open_interest"] = rows["open_interest"].astype(object)
        rows.loc[rows.index[1], "open_interest"] = "bad"
        with self.assertRaisesRegex(ValueError, "numeric"):
            build_cot_features(rows)

    def test_feature_definitions_disclose_native_lineage_and_non_pit_status(self):
        self.assertEqual(set(FEATURE_DEFINITIONS), {
            "macro_native_change", "cot_net_position_change", "cot_net_position_share"
        })
        for definition in FEATURE_DEFINITIONS.values():
            self.assertEqual(definition["availability_class"], "HISTORICAL_DESCRIPTIVE_ONLY")
            self.assertIn("no ", definition["availability_rule"])
            self.assertTrue(definition["source_columns"])


if __name__ == "__main__":
    unittest.main()
