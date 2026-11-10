import unittest

import numpy as np
import pandas as pd

from quant.eda.feature_diagnostics import PERMITTED_FEATURES, diagnose_features


class FeatureDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        n = 60
        idx = pd.RangeIndex(n)
        x = np.arange(n, dtype=float)
        self.data = pd.DataFrame({
            "log_return_1": x,
            "momentum_20": np.sin(x),
            "y1": x + np.cos(x),
            "y5": x[::-1].copy(),
        }, index=idx)
        self.folds = {"fold_1": list(range(20, 40)), "fold_2": list(range(40, 60))}

    def _run(self, frame=None, folds=None, features=None):
        return diagnose_features(frame if frame is not None else self.data,
                                 folds=self.folds if folds is None else folds,
                                 targets={1: "y1", 5: "y5"},
                                 feature_columns=features or ("log_return_1", "momentum_20"))

    def test_requires_explicit_folds_and_only_registry_permitted_features(self):
        with self.assertRaisesRegex(ValueError, "chronological validation folds"):
            diagnose_features(self.data, folds=None, targets={1: "y1"})
        self.assertEqual(len(PERMITTED_FEATURES), 14)
        with self.assertRaisesRegex(ValueError, "permitted close-derived"):
            self._run(features=("macro_release_value",))

    def test_out_of_fold_tampering_does_not_change_fold_statistics(self):
        before = self._run()
        changed = self.data.copy()
        changed.loc[:19, "log_return_1"] = 1e12
        changed.loc[:19, "momentum_20"] = -1e12
        after = self._run(changed)
        for feature_id in ("log_return_1", "momentum_20"):
            a = next(r for r in before["features"] if r["feature_id"] == feature_id)
            b = next(r for r in after["features"] if r["feature_id"] == feature_id)
            self.assertEqual(a["folds"], b["folds"])
            self.assertEqual(a["redundancy_by_fold"], b["redundancy_by_fold"])

    def test_constant_and_missing_values_fail_closed_without_imputation(self):
        frame = self.data.copy()
        frame["log_return_1"] = 3.0
        frame.loc[20:24, "log_return_1"] = np.nan
        frame.loc[25, "log_return_1"] = np.inf
        result = self._run(frame, features=("log_return_1",))
        record = result["features"][0]
        self.assertEqual(record["folds"]["fold_1"]["missing"], 5)
        self.assertEqual(record["folds"]["fold_1"]["infinite"], 1)
        self.assertIsNone(record["folds"]["fold_1"]["targets"]["1"]["pearson_ic"])
        self.assertIsNone(record["folds"]["fold_1"]["targets"]["1"]["rank_ic"])
        self.assertEqual(result["selected_features"], [])
        family = result["multiple_testing_family"]
        self.assertEqual(family["family_size"], 1 * 2 * 2 * 2)
        self.assertEqual(family["unavailable_hypotheses_counted_as_p_one"], family["family_size"])
        for fold in record["folds"].values():
            for target in fold["targets"].values():
                self.assertEqual(target["p_values"], {"pearson_ic": 1.0, "rank_ic": 1.0})
                self.assertEqual(target["holm_adjusted_p_values"], {"pearson_ic": 1.0, "rank_ic": 1.0})

    def test_rejects_fold_tampering_and_out_of_order_folds(self):
        with self.assertRaisesRegex(ValueError, "outside data"):
            self._run(folds={"fold": [100]})
        with self.assertRaisesRegex(ValueError, "chronological"):
            self._run(folds={"later": [40, 41], "earlier": [20, 21]})

    def test_ic_has_serial_overlap_assumptions_and_exploratory_status(self):
        result = self._run()
        self.assertEqual(result["classification"], "EXPLORATORY")
        self.assertEqual(result["warning"], "NOT VALIDATED / NOT FOR TRADING")
        self.assertIn("Newey-West", result["uncertainty_method"]["method"])
        first = result["features"][0]["folds"]["fold_1"]["targets"]["5"]
        self.assertIsNotNone(first["pearson_ic"])
        self.assertIsNotNone(first["rank_ic"])
        self.assertGreaterEqual(first["pearson_uncertainty"]["hac_lag"], 4)


if __name__ == "__main__":
    unittest.main()
