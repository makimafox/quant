import unittest

import numpy as np
import pandas as pd

from quant.eda.phase15_3_fair_cutoff import (
    ALPHAS,
    BLOCK_LENGTHS,
    MODEL_NAMES,
    _audit_and_metrics,
    _paired_bootstrap,
    _fit_gaussian_garch11,
    _select_alpha,
    as_of_history,
    build_fair_cutoff_features,
    cumulative_garch_forecast,
    future_variance_target,
    qlike_row_losses,
)
from quant.eda.phase15_3_independent_audit import _literal_qlike
from quant.models.evaluation import create_nested_evaluation, FROZEN_DEVELOPMENT_CUTOFF


def real_shape_fixture(n=720):
    rng = np.random.default_rng(15153)
    close = 1800 * np.exp(np.cumsum(rng.normal(0, 0.008, n)))
    opened = close * np.exp(rng.normal(0, 0.001, n))
    high = np.maximum(opened, close) * np.exp(rng.uniform(0.001, 0.01, n))
    low = np.minimum(opened, close) * np.exp(-rng.uniform(0.001, 0.01, n))
    return pd.DataFrame({
        "trade_date": pd.bdate_range("2018-01-01", periods=n),
        "open": opened, "high": high, "low": low, "close": close,
    })


class FairCutoffFeatureTests(unittest.TestCase):
    def test_fixed_and_har_features_use_completed_bar_t_and_ignore_later_mutation(self):
        frame = real_shape_fixture()
        panel, har = build_fair_cutoff_features(frame)
        t = 300
        expected_return = np.log(frame.close.iloc[t] / frame.close.iloc[t - 1])
        self.assertAlmostEqual(panel.squared_return.iloc[t], expected_return**2, places=15)
        self.assertAlmostEqual(har.daily_variance_1.iloc[t], expected_return**2, places=15)
        self.assertAlmostEqual(har.daily_variance_mean_5.iloc[t],
                               np.mean(np.square(np.diff(np.log(frame.close.iloc[t-5:t+1])))), places=15)
        altered = frame.copy()
        altered.loc[t+1:, ["open", "high", "low", "close"]] *= 1.25
        changed_panel, changed_har = build_fair_cutoff_features(altered)
        pd.testing.assert_frame_equal(panel.loc[:t], changed_panel.loc[:t])
        pd.testing.assert_frame_equal(har.loc[:t], changed_har.loc[:t])

    def test_history_contains_origin_return_and_never_future_return(self):
        daily = np.arange(12, dtype=float)**2
        history = as_of_history(daily, 7)
        np.testing.assert_array_equal(history, daily[:8])
        altered = daily.copy(); altered[8:] *= 100
        np.testing.assert_array_equal(as_of_history(altered, 7), history)

    def test_forward_target_uses_only_returns_after_origin(self):
        close = np.array([100.0, 102.0, 101.0, 103.0, 99.0, 105.0])
        expected = sum(np.log(close[i] / close[i-1])**2 for i in (3, 4))
        self.assertAlmostEqual(future_variance_target(close, 2, 2), expected, places=15)
        altered = close.copy(); altered[5] *= 2
        self.assertAlmostEqual(future_variance_target(altered, 2, 2), expected, places=15)


class ForecastAndScoringTests(unittest.TestCase):
    def test_fixed_gaussian_garch_fit_is_one_positive_training_only_recipe(self):
        rng = np.random.default_rng(15153)
        returns = rng.normal(0, 0.01, 240)
        params, initial_variance = _fit_gaussian_garch11(returns)
        self.assertEqual(params["status"], "completed")
        self.assertEqual(params["distribution"], "gaussian")
        self.assertGreater(params["omega"], 0)
        self.assertGreaterEqual(params["alpha_1"], 0)
        self.assertGreaterEqual(params["beta_1"], 0)
        self.assertLess(params["persistence"], 1)
        self.assertGreater(initial_variance, 0)

    def test_garch_multistep_forecast_uses_observed_returns_through_t_only(self):
        returns = np.array([np.nan, .01, -.02, .03, -.01, .02, .5, -.4])
        params = {"omega": 1e-5, "alpha_1": .08, "beta_1": .88, "mean_return": 0.0}
        base = cumulative_garch_forecast(returns, 5, 3, params, 1e-4)
        altered = returns.copy(); altered[6:] *= 100
        self.assertEqual(cumulative_garch_forecast(altered, 5, 3, params, 1e-4), base)
        self.assertGreater(base, 0)

    def test_qlike_reference_handles_zero_target_and_positive_floor(self):
        got = qlike_row_losses(np.array([0.0, .04]), np.array([1e-15, .02]))
        expected = np.array([np.log(1e-12), np.log(.02) + 2.0])
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-14)

    def test_qlike_rejects_invalid_inputs(self):
        for y, f in (([1], [0]), ([1], [-1]), ([np.nan], [1]), ([-1], [1]), ([1], [np.inf])):
            with self.subTest(y=y, f=f), self.assertRaises(ValueError):
                qlike_row_losses(np.asarray(y), np.asarray(f))

    def test_separate_independent_reference_qlike_is_literal_log_f_plus_y_over_f(self):
        y = np.array([0.0, .04, .01])
        f = np.array([.02, .02, .02])
        expected = np.log(f) + y / f
        np.testing.assert_array_equal(_literal_qlike(y, f), expected)

    def test_metrics_return_all_paired_comparisons_and_familywise_intervals(self):
        records = []
        for h in (1, 5, 20):
            for fold in (1, 2, 3):
                for j in range(3):
                    origin = fold * 100 + j * 30
                    y = .001 * (1 + .1*j + .03*fold)
                    row = {"dataset_id":"fixture", "horizon":h, "fold_id":fold,
                           "origin_index":origin, "origin_date":f"2020-01-{fold*3+j+1:02d}",
                           "target_source_start_index":origin+1, "target_end_index":origin+h,
                           "target_end_date":f"2020-02-{fold*3+j+1:02d}", "actual_variance":y,
                           "max_feature_source_index":origin, "max_observed_forecast_return_index":origin,
                           "training_target_max_end_index":origin-1, "garch_fit_return_end_index":origin-20,
                           "fixed_panel_selected_alpha":1., "har_selected_alpha":1., "garch_available":True}
                    for model in MODEL_NAMES:
                        row[f"max_source_index_{model}"] = origin-1 if model == "training_mean_variance" else origin
                        row[model] = y * (1.02 + .01*MODEL_NAMES.index(model))
                    records.append(row)
        summary, _, _, _ = _audit_and_metrics(pd.DataFrame(records), {})
        self.assertEqual(len(summary["paired_comparisons"]), 21)  # 18 pairs plus 3 coverage records
        for h in (1, 5, 20):
            pair = summary["paired_comparisons"][f"h{h}:fixed_panel_ridge"]
            self.assertEqual(pair["n_common_rows"], 9)
            self.assertEqual(pair["bootstrap"]["replicates"], 10_000)
            self.assertTrue(pair["bootstrap"]["intervals"][0][
                "familywise_bonferroni_95_interval_18_comparisons"])

    def test_alpha_selection_is_deterministic_on_frozen_inner_folds(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(120, 3)); y = np.exp(x[:, 0] * .15 + rng.normal(0, .2, 120))
        train1, valid1 = np.arange(0, 40), np.arange(40, 60)
        train2, valid2 = np.arange(0, 60), np.arange(60, 80)
        from quant.models.evaluation import EvaluationFold
        folds = (EvaluationFold(1, tuple(train1), tuple(valid1), (), ()),
                 EvaluationFold(2, tuple(train2), tuple(valid2), (), ()))
        first = _select_alpha(x, y, folds)
        x[80:] *= 1000; y[80:] *= 1000
        second = _select_alpha(x, y, folds)
        self.assertEqual(first, second)
        self.assertIn(first[0], ALPHAS)

    def test_paired_bootstrap_repeats_exactly_for_same_seed(self):
        from numpy.random import default_rng
        folds = [np.linspace(-.2, .3, 75), np.linspace(-.1, .5, 80), np.linspace(-.4, .1, 82)]
        first = _paired_bootstrap(folds, BLOCK_LENGTHS[5], default_rng(15153))
        second = _paired_bootstrap(folds, BLOCK_LENGTHS[5], default_rng(15153))
        self.assertEqual(first, second)
        self.assertIn("familywise_bonferroni_95_interval_18_comparisons", first["intervals"][0])


class PurgingTests(unittest.TestCase):
    def test_expanding_outer_and_inner_splits_purge_closed_horizon_labels(self):
        dates = pd.bdate_range("2016-01-01", periods=720, tz="UTC")
        h = 20
        ends = dates[np.minimum(np.arange(len(dates)) + h, len(dates)-1)]
        nested = create_nested_evaluation(dates, dates, ends, horizon=h,
                                          development_cutoff=FROZEN_DEVELOPMENT_CUTOFF)
        for fold in nested.outer_folds:
            self.assertEqual(len(fold.purged_indices), h)
            self.assertEqual(len(fold.embargoed_indices), 0)
            self.assertLess(max(fold.train_indices), min(fold.evaluation_indices))
        for fold_group in nested.inner_folds:
            for fold in fold_group:
                self.assertEqual(len(fold.purged_indices), h)
                self.assertEqual(len(fold.embargoed_indices), 0)


if __name__ == "__main__":
    unittest.main()
