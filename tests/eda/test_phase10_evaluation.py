from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quant.models.evaluation import (
    FROZEN_DEVELOPMENT_CUTOFF,
    create_nested_evaluation,
    protocol_preregistration,
    _make_fold,
)


class Phase10EvaluationTests(unittest.TestCase):
    def _fixture(self, count: int = 500, horizon: int = 5):
        decisions = pd.date_range("2023-08-01", periods=count, freq="D", tz="UTC")
        # The label begins after the decision and ends at its actual horizon;
        # this deliberately creates interval overlap across adjacent rows.
        starts = decisions + pd.Timedelta(hours=1)
        ends = decisions + pd.Timedelta(days=horizon)
        return decisions, starts, ends

    def test_nested_splits_are_chronological_purged_and_respect_frozen_label_cutoff(self):
        cutoff = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF)
        for horizon in (1, 5, 20):
            decisions, starts, ends = self._fixture(horizon=horizon)
            result = create_nested_evaluation(
                decisions, starts, ends, horizon=horizon, n_outer=3, n_inner=2,
                development_cutoff=cutoff,
                minimums={"outer_train": 60, "outer_eval": 20, "inner_train": 40, "inner_eval": 10},
            )
            folds = list(result.outer_folds) + [inner for group in result.inner_folds for inner in group]
            for fold in folds:
                self.assertTrue(fold.train_indices)
                self.assertTrue(fold.evaluation_indices)
                self.assertLess(max(fold.train_indices), min(fold.evaluation_indices))
                for idx in fold.train_indices + fold.evaluation_indices:
                    self.assertLess(decisions[idx], cutoff)
                    self.assertLess(ends[idx], cutoff)
                for train_idx in fold.train_indices:
                    for eval_idx in fold.evaluation_indices:
                        self.assertFalse(starts[train_idx] <= ends[eval_idx] and starts[eval_idx] <= ends[train_idx])
            for outer_fold, inner_folds in zip(result.outer_folds, result.inner_folds):
                for inner in inner_folds:
                    self.assertTrue(set(inner.train_indices).issubset(outer_fold.train_indices))
                    self.assertTrue(set(inner.evaluation_indices).issubset(outer_fold.train_indices))
            # Rows whose labels reach the inspected-segment boundary never
            # enter even an evaluation fold, irrespective of target horizon.
            excluded = {i for i, end in enumerate(ends) if end >= cutoff}
            used = {i for fold in folds for i in fold.train_indices + fold.evaluation_indices}
            self.assertTrue(excluded.isdisjoint(used))

    def test_protocol_preregisters_horizons_metrics_baselines_and_embargo(self):
        for horizon in (1, 5, 20):
            protocol = protocol_preregistration(horizon)
            self.assertEqual(protocol["horizon"], horizon)
            self.assertEqual(protocol["primary_metric"], "RMSE")
            self.assertIn("persistence", " ".join(protocol["trial_registry"]))
            self.assertIn("interval", protocol["purge_policy"])
            self.assertIn("zero additional", protocol["embargo_policy"])
            self.assertIn(FROZEN_DEVELOPMENT_CUTOFF, protocol["development_window_rule"])
            self.assertTrue(protocol["adaptive_status"].startswith("ADAPTIVE_EXPLORATORY"))
            self.assertIn("not authenticated", protocol["timestamp_semantics"])
            self.assertIn("no elapsed-time interpretation", protocol["timestamp_semantics"])
            self.assertEqual(protocol["sklearn_version"], "1.9.1")
            self.assertIn("inner chronological folds", protocol["preprocessing"]["tuning_scope"])
            models = protocol["candidate_models"]
            self.assertEqual(models["ridge"]["alpha_grid"], [0.1, 1.0, 10.0])
            self.assertEqual(models["ridge"]["feature_sets"], ["all_permitted_features", "leave_one_feature_family_out_each"])
            self.assertEqual(models["elastic_net"]["alpha_grid"], [0.0001, 0.001, 0.01])
            self.assertEqual(models["elastic_net"]["l1_ratio_grid"], [0.2, 0.8])
            self.assertEqual(models["random_forest_regressor"], {
                "n_estimators": 100, "max_depth": 4, "min_samples_leaf": 10,
                "max_features": 0.7, "random_state_rule": "seed + outer_fold_index", "seed": 2718, "n_jobs": 1,
            })
            self.assertEqual(models["hist_gradient_boosting_regressor"], {
                "max_iter": 100, "max_leaf_nodes": 7, "min_samples_leaf": 20,
                "l2_regularization": 1.0, "learning_rate": 0.05,
                "random_state_rule": "seed + outer_fold_index", "seed": 2718,
            })
            self.assertEqual(protocol_preregistration(horizon, seed=47)["candidate_models"]["random_forest_regressor"]["seed"], 47)

    def test_insufficient_development_sample_fails_closed(self):
        decisions, starts, ends = self._fixture(count=100)
        with self.assertRaisesRegex(ValueError, "insufficient sample"):
            create_nested_evaluation(
                decisions, starts, ends, horizon=5,
                development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
                minimums={"outer_train": 60, "outer_eval": 20, "inner_train": 40, "inner_eval": 10},
            )

    def test_naive_or_misaligned_timestamp_inputs_fail(self):
        decisions, starts, ends = self._fixture()
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            create_nested_evaluation(
                decisions.tz_localize(None), starts, ends, horizon=5,
                development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
                minimums={"outer_train": 60, "outer_eval": 20, "inner_train": 40, "inner_eval": 10},
            )
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            create_nested_evaluation(decisions, starts[:-1], ends, horizon=5, development_cutoff=FROZEN_DEVELOPMENT_CUTOFF)

    def test_vectorized_fold_purge_matches_closed_interval_overlap_definition(self):
        rng = np.random.default_rng(2718)
        decisions = pd.date_range("2024-01-01", periods=180, freq="D", tz="UTC")
        starts = decisions + pd.to_timedelta(rng.integers(0, 24, len(decisions)), unit="h")
        ends = starts + pd.to_timedelta(rng.integers(1, 25, len(decisions)), unit="D")
        evaluation = tuple(range(130, 180))
        candidates = tuple(range(130))

        expected_purged = tuple(i for i in candidates if any(
            starts[i] <= ends[j] and starts[j] <= ends[i] for j in evaluation
        ))
        expected_train = tuple(i for i in candidates if i not in set(expected_purged))
        fold = _make_fold(1, candidates, evaluation, starts, ends)

        self.assertEqual(fold.purged_indices, expected_purged)
        self.assertEqual(fold.train_indices, expected_train)
        self.assertEqual(fold.evaluation_indices, evaluation)

    def test_non_frozen_cutoff_is_rejected(self):
        decisions, starts, ends = self._fixture()
        with self.assertRaisesRegex(ValueError, "frozen Phase 9 boundary"):
            create_nested_evaluation(decisions, starts, ends, horizon=5, development_cutoff="2024-11-21T00:00:00Z")


if __name__ == "__main__":
    unittest.main()
