import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import quant.models.benchmark as benchmark_module
from quant.models.benchmark import _pipe, benchmark_nested
from quant.models.evaluation import EvaluationFold, NestedEvaluation
from quant.eda.exploratory import build_exploratory_xauusd_dataset
from quant.models.baseline import train_baseline


def _protocol():
    # Chronological disjoint windows over 120 development rows. Training
    # indices expand and supplied inner folds remain before each outer window.
    outer = (
        EvaluationFold(1, tuple(range(0, 30)), tuple(range(30, 40)), (), ()),
        EvaluationFold(2, tuple(range(0, 40)), tuple(range(40, 50)), (), ()),
        EvaluationFold(3, tuple(range(0, 50)), tuple(range(50, 60)), (), ()),
    )
    inner = (
        (EvaluationFold(1, tuple(range(0, 15)), tuple(range(15, 20)), (), ()),
         EvaluationFold(2, tuple(range(0, 20)), tuple(range(20, 25)), (), ())),
        (EvaluationFold(1, tuple(range(0, 20)), tuple(range(20, 25)), (), ()),
         EvaluationFold(2, tuple(range(0, 25)), tuple(range(25, 30)), (), ())),
        (EvaluationFold(1, tuple(range(0, 25)), tuple(range(25, 30)), (), ()),
         EvaluationFold(2, tuple(range(0, 30)), tuple(range(30, 35)), (), ())),
    )
    return NestedEvaluation(1, outer, inner)


class Phase10BenchmarkTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.x = pd.DataFrame(rng.normal(size=(70, 5)), columns=["log_return_1", "vol", "trend", "range", "volatility_regime_ratio_20_60"])
        self.x.loc[3:5, "vol"] = np.nan
        self.y = 0.15 * self.x["trend"].fillna(0).to_numpy() + rng.normal(scale=.7, size=70)
        self.protocol = _protocol()

    def test_benchmark_is_seeded_adaptive_and_has_fold_local_baselines(self):
        groups = {"price": ["log_return_1", "trend"], "volatility": ["vol"], "range": ["range"]}
        a = benchmark_nested(self.x, self.y, self.protocol, feature_groups=groups,
                             seed=31, include_trees=False, bootstrap_replicates=50)
        b = benchmark_nested(self.x, self.y, self.protocol, feature_groups=groups,
                             seed=31, include_trees=False, bootstrap_replicates=50)
        self.assertEqual(a, b)
        self.assertEqual(a["status"], "ADAPTIVE_EXPLORATORY")
        self.assertIn("NOT FOR TRADING", a["warning"])
        self.assertEqual(len(a["models"]["historical_mean"]), 3)
        self.assertEqual(len(a["models"]["persistence"]), 3)
        self.assertEqual(a["trial_count"], 63)
        self.assertEqual(sum(row["model"] == "ridge_ablation" for row in a["trial_ledger"]), 12)
        self.assertEqual(a["multiplicity"]["method"], "pending_global_adjustment_by_runner")
        control = a["negative_control"]
        self.assertEqual(control["classification"], "SANITY_CONTROL_ONLY")
        self.assertEqual(control["replicates_per_outer_fold"], 50)
        self.assertEqual(control["total_replicates"], 150)
        self.assertFalse(control["reproducible_improvement_flag"])
        self.assertEqual(control, b["negative_control"])
        self.assertEqual(set(a["comparisons_vs_baselines"]),
                         {"ridge", "elastic_net", "random_forest", "hist_gradient_boosting"})
        self.assertEqual(set(a["comparisons_vs_baselines"]["ridge"]),
                         {"zero_return", "historical_mean", "persistence"})
        self.assertIn("paired_rmse_delta_block_bootstrap_95pct",
                      a["comparisons_vs_baselines"]["ridge"]["historical_mean"])
        self.assertEqual(a["ablations"]["volatility"]["removed_features"], ["vol"])
        self.assertIn("raw_diagnostic_iid_squared_error_p", a["comparisons_vs_zero"]["ridge"])
        self.assertEqual(set(a["models"]["ridge"][0]["rmse_delta_vs_baselines"]),
                         {"zero_return", "historical_mean", "persistence"})
        self.assertEqual(a["comparisons_vs_zero"]["ridge"]["bootstrap"],
                         {"seed": 33, "replicates": 50, "block_length": 4})
        regime = a["models"]["ridge"][0]["regime_metrics"]
        expected_threshold = np.quantile(self.x.iloc[:30]["volatility_regime_ratio_20_60"], .75)
        self.assertEqual(regime["training_only_threshold"], expected_threshold)
        self.assertIn("high_volatility", regime["groups"])
        self.assertNotIn("pickle", str(a).lower())

    def test_persistence_is_scaled_to_cumulative_horizon_target(self):
        protocol = NestedEvaluation(5, self.protocol.outer_folds, self.protocol.inner_folds)
        card = benchmark_nested(self.x, self.y, protocol, seed=5, include_trees=False,
                                bootstrap_replicates=20)
        fold = self.protocol.outer_folds[0]
        va = np.asarray(fold.evaluation_indices)
        expected = 5 * self.x.iloc[va]["log_return_1"].to_numpy()
        actual_metrics = card["models"]["persistence"][0]
        self.assertAlmostEqual(actual_metrics["rmse"], np.sqrt(np.mean((self.y[va] - expected) ** 2)))

    def test_tree_pipelines_impute_without_standardizing(self):
        self.assertEqual(list(_pipe("random_forest", {}, 1).named_steps), ["simpleimputer", "randomforestregressor"])
        self.assertEqual(list(_pipe("hist_gradient_boosting", {}, 1).named_steps),
                         ["simpleimputer", "histgradientboostingregressor"])

    def test_incompatible_optional_tree_records_skip_instead_of_aborting(self):
        original_pipe = benchmark_module._pipe

        def failing_histogram(kind, params, seed):
            if kind == "hist_gradient_boosting":
                raise ValueError("synthetic buffer compatibility failure")
            return original_pipe(kind, params, seed)

        with patch.object(benchmark_module, "_pipe", side_effect=failing_histogram):
            result = benchmark_nested(self.x, self.y, self.protocol, seed=5,
                                      include_trees=True, bootstrap_replicates=5)
        self.assertIn("synthetic buffer compatibility failure",
                      result["skipped_models"]["hist_gradient_boosting"])
        comparison = result["comparisons_vs_baselines"]["hist_gradient_boosting"]["zero_return"]
        self.assertEqual(comparison["status"], "UNAVAILABLE_COUNTED_AS_P_ONE")

    def test_rejects_invalid_data_or_missing_nested_folds(self):
        bad = self.x.copy()
        bad.iloc[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "infinity"):
            benchmark_nested(bad, self.y, self.protocol, include_trees=False)
        broken = NestedEvaluation(1, self.protocol.outer_folds, ())
        with self.assertRaisesRegex(ValueError, "matching"):
            benchmark_nested(self.x, self.y, broken, include_trees=False)

    def test_exploratory_baseline_forwards_seed_to_bootstrap(self):
        root = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(44)
        prices = 2000 * np.exp(np.cumsum(rng.normal(0, .004, 190)))
        source = root / "prices.csv"
        pd.DataFrame({"trade_date": pd.bdate_range("2024-01-01", periods=len(prices)).strftime("%Y-%m-%d"),
                      "symbol": "XAUUSD", "close": prices, "source": "tradingview"}).to_csv(source, index=False)
        dataset = root / "dataset"
        build_exploratory_xauusd_dataset(source, dataset, horizon=1)
        a = train_baseline(dataset, root / "a", model="ridge", mode="exploratory_unverified", seed=9)
        b = train_baseline(dataset, root / "b", model="ridge", mode="exploratory_unverified", seed=9)
        c = train_baseline(dataset, root / "c", model="ridge", mode="exploratory_unverified", seed=10)
        self.assertEqual(a["metrics"]["bootstrap_seed"], 9)
        self.assertEqual(a["metrics"]["moving_block_bootstrap_95pct"], b["metrics"]["moving_block_bootstrap_95pct"])
        self.assertNotEqual(a["metrics"]["moving_block_bootstrap_95pct"], c["metrics"]["moving_block_bootstrap_95pct"])


if __name__ == "__main__":
    unittest.main()
