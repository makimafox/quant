"""Synthetic-only tests for Phase 19.4 conditional diagnostic primitives."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from quant.eda.phase19_2_feature_evolution import build_candidate_features
from quant.eda.phase19_3_real_evolution import prepare
from quant.eda.phase19_4_conditional import (
    CANDIDATES, StandardizedRidgeResidualizer, _tail_summary, holm_adjust,
    paired_block_bootstrap, run_conditional_stage,
)


def _bars(n: int = 650) -> pd.DataFrame:
    rng = np.random.default_rng(194)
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


class StandardizedResidualizerTests(unittest.TestCase):
    def test_residualizer_uses_fit_sample_scaling_and_preserves_missing_response(self):
        rng = np.random.default_rng(1941)
        x_train = rng.normal(size=(160, 2))
        y_train = 1e-5 + 2e-6*x_train[:, 0] + rng.normal(0, 1e-6, len(x_train))
        y_train[4] = np.nan
        model, residual = StandardizedRidgeResidualizer.fit(x_train, y_train)
        self.assertEqual(model.fit_rows, 159)
        self.assertTrue(np.isnan(residual[4]))
        self.assertAlmostEqual(float(model.y_scaler.mean_[0]), float(np.nanmean(y_train)))
        x_eval = rng.normal(100, 20, size=(20, 2))
        y_eval = rng.normal(10, 1, size=20)
        transformed = model.transform(x_eval, y_eval)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertAlmostEqual(float(model.y_scaler.mean_[0]), float(np.nanmean(y_train)))

    def test_zero_variance_response_fails_closed(self):
        x = np.arange(30, dtype=float).reshape(15, 2)
        with self.assertRaisesRegex(ValueError, "zero or invalid training scale"):
            StandardizedRidgeResidualizer.fit(x, np.ones(15))


class Phase194ConditionalTests(unittest.TestCase):
    def test_conditional_stage_requires_the_predeclared_trigger(self):
        with self.assertRaisesRegex(ValueError, "requires the frozen Stage 2 trigger"):
            run_conditional_stage({}, trigger_passed=False, bootstrap_replicates=8)

    def test_synthetic_nested_comparison_has_nine_matched_questions(self):
        prepared = prepare(_bars())
        result = run_conditional_stage(prepared, trigger_passed=True,
                                       bootstrap_replicates=24)
        self.assertEqual(result["classification"], "UNVERIFIED_EXPLORATORY_REAL")
        self.assertEqual(result["hypothesis_count"], 9)
        self.assertEqual(len(result["paired_loss_summary"]), 9)
        self.assertEqual(len(result["associations"]), 3*3*3*2)
        self.assertTrue(all(row["status"] == "OK" for row in result["paired_loss_summary"]))
        keys = [(row["candidate_id"], row["horizon"], row["origin_index"], row["target_end_index"])
                for row in result["matched_predictions"]]
        self.assertEqual(len(keys), len(set(keys)))
        for row in result["matched_predictions"]:
            self.assertEqual(row["target_end_index"], row["origin_index"] + row["horizon"])
            self.assertGreater(row["parent_forecast"], 0)
            self.assertGreater(row["augmented_forecast"], 0)
        self.assertFalse(result["raw_warehouse_rows_persisted"])

    def test_degenerate_candidate_residualizer_is_nonwin_with_null_inference(self):
        prepared = prepare(_bars())
        prepared["candidate_values"] = dict(prepared["candidate_values"])
        prepared["candidate_values"][CANDIDATES[0]] = np.ones_like(
            prepared["candidate_values"][CANDIDATES[0]])
        result = run_conditional_stage(prepared, trigger_passed=True,
                                       bootstrap_replicates=16)
        rows = [row for row in result["paired_loss_summary"]
                if row["candidate_id"] == CANDIDATES[0]]
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row["status"], "INSUFFICIENT_VALID_OUTER_FOLDS")
            self.assertEqual(row["paired_n"], 0)
            self.assertIsNone(row["centered_bootstrap_p"])
            self.assertIsNone(row["familywise_interval_95_bonferroni_9"])
            self.assertEqual(row["holm_adjusted_p"], 1.0)

    def test_bootstrap_is_reproducible_and_tail_statistics_are_bounded(self):
        folds = [np.linspace(-.1, .1, 35), np.linspace(-.2, .05, 31), np.linspace(-.1, .3, 28)]
        first = paired_block_bootstrap(folds, 5, replicates=100, seed=194)
        second = paired_block_bootstrap(folds, 5, replicates=100, seed=194)
        self.assertEqual(first, second)
        self.assertEqual(first["registered_longest_block"], max(first["block_union"]))
        self.assertEqual(len(first["familywise_interval_95_bonferroni_9"]), 2)
        summary = _tail_summary(np.concatenate(folds))
        self.assertGreaterEqual(summary["top_positive_1pct_contribution"], 0)
        self.assertLessEqual(summary["top_positive_1pct_contribution"], 1)
        self.assertGreaterEqual(summary["top_positive_5pct_contribution"],
                                summary["top_positive_1pct_contribution"])

    def test_bootstrap_accepts_two_valid_outer_folds_per_protocol(self):
        result = paired_block_bootstrap([np.array([-.1, .2, -.05]),
                                         np.array([.03, .02, -.01])],
                                        1, replicates=40, seed=1943)
        self.assertAlmostEqual(result["observed_mean_delta"], np.mean([-.1, .2, -.05, .03, .02, -.01]))
        self.assertIsNotNone(result["familywise_interval_95_bonferroni_9"])

    def test_holm_adjustment_uses_fixed_nine_hypothesis_family(self):
        raw = {f"q{i}": i/20 for i in range(9)}
        with self.assertRaisesRegex(ValueError, "exactly 9"):
            holm_adjust({"only": .05})
        adjusted = holm_adjust(raw)
        self.assertEqual(set(adjusted), set(raw))
        self.assertTrue(all(adjusted[k] >= raw[k] for k in raw))
        self.assertTrue(all(0 <= value <= 1 for value in adjusted.values()))

    def test_shuffled_label_negative_control_is_software_only(self):
        rng = np.random.default_rng(1942)
        feature = rng.normal(size=500)
        target = feature + rng.normal(0, .1, size=len(feature))
        shuffled = target[rng.permutation(len(target))]
        original_corr = np.corrcoef(feature, target)[0, 1]
        shuffled_corr = np.corrcoef(feature, shuffled)[0, 1]
        self.assertGreater(abs(original_corr), .8)
        self.assertLess(abs(shuffled_corr), .15)

    def test_future_ohlc_perturbation_does_not_change_prior_candidate_features(self):
        bars = _bars(120)
        original = build_candidate_features(bars)
        perturbed = bars.copy()
        perturbed.loc[90:, ["open", "high", "low", "close"]] *= 1.7
        changed = build_candidate_features(perturbed)
        pd.testing.assert_frame_equal(original.iloc[:90].reset_index(drop=True),
                                      changed.iloc[:90].reset_index(drop=True))


if __name__ == "__main__":
    unittest.main()
