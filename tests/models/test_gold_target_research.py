"""Target construction, calibration, and task-specific metric contracts."""

import numpy as np
import pandas as pd
import pytest

from quant.models.target_research import (
    apply_calibrator,
    apply_volatility_regimes,
    assert_purged_temporal_partition,
    classification_forecast_metrics,
    classification_reliability,
    conditional_return_by_prediction_quantile,
    construct_gold_targets,
    fit_linear_calibrator,
    fit_shrinkage_calibrator,
    fit_variance_scaler,
    fit_volatility_regime_thresholds,
    invert_volatility_normalized_forecast,
    purged_inner_walk_forward_folds,
    quantile_forecast_metrics,
    return_forecast_metrics,
    return_metrics_by_regime,
    target_distribution_summary,
    target_distribution_tables,
    volatility_baseline_forecasts,
    volatility_forecast_metrics,
    write_target_distribution_artifacts,
)


def test_horizon_targets_preserve_indices_and_do_not_cross_development_boundary():
    close = np.exp(np.cumsum(np.r_[5.0, np.linspace(-0.01, 0.01, 80)]))
    targets = construct_gold_targets(close, (1, 5, 20), volatility_window=10,
                                     min_volatility_observations=5)
    np.testing.assert_array_equal(targets.original_timeline_index, np.arange(len(close)))
    assert np.isnan(targets.raw_log_return_h5.iloc[-5:]).all()
    assert np.isnan(targets.future_realized_volatility_h20.iloc[-20:]).all()
    i, h = 24, 5
    expected = np.log(close[i + h] / close[i])
    assert targets.loc[i, "raw_log_return_h5"] == pytest.approx(expected)
    expected_rv = np.sqrt(np.sum(np.diff(np.log(close[i:i + h + 1])) ** 2))
    assert targets.loc[i, "future_realized_volatility_h5"] == pytest.approx(expected_rv)

    boundary = 64
    dev_targets = construct_gold_targets(close[:boundary], (1, 5, 20), volatility_window=10,
                                         min_volatility_observations=5)
    for horizon in (1, 5, 20):
        valid = dev_targets[f"raw_log_return_h{horizon}"].dropna().index.to_numpy()
        assert (valid + horizon < boundary).all()
    construct_gold_targets(close, (1,), volatility_window=2)
    with pytest.raises(ValueError, match="min_volatility_observations"):
        construct_gold_targets(close, (1,), volatility_window=4, min_volatility_observations=0)


def test_purged_temporal_partition_enforces_order_overlap_and_boundary():
    assert_purged_temporal_partition(np.arange(0, 20), np.arange(25, 40), horizon=5, boundary=64)
    with pytest.raises(ValueError, match="overlap"):
        assert_purged_temporal_partition(np.arange(0, 21), np.arange(25, 40), horizon=5, boundary=64)
    with pytest.raises(ValueError, match="strict development boundary"):
        assert_purged_temporal_partition(np.arange(0, 40), np.arange(45, 60), horizon=5, boundary=64)
    with pytest.raises(ValueError, match="integers"):
        assert_purged_temporal_partition([0.5, 1.5], [5, 6], horizon=1)


def test_frozen_nested_inner_folds_are_expanding_and_horizon_purged():
    outer_training = np.arange(0, 1000, dtype=int)
    folds = purged_inner_walk_forward_folds(outer_training, horizon=20, boundary=1400)
    assert [name for name, _, _ in folds] == ["inner_1", "inner_2"]
    for _, fit, validation in folds:
        assert set(fit).issubset(set(outer_training))
        assert set(validation).issubset(set(outer_training))
        assert_purged_temporal_partition(fit, validation, horizon=20, boundary=1400)
    assert len(np.intersect1d(folds[1][1], folds[0][2])) > 0


def test_volatility_normalization_uses_lagged_scale_and_inverts_to_raw_units():
    close = np.exp(np.cumsum(np.r_[5.0, [0.01, -0.02, 0.005, 0.03, -0.01, 0.02, -0.015, 0.004]]))
    targets = construct_gold_targets(close, (3,), volatility_window=4, min_volatility_observations=2)
    i = 6
    # The target origin is row i; shifted rolling volatility ends at i - 1.
    past_daily = np.diff(np.log(close))[i - 5:i - 1]
    expected_scale = np.std(past_daily, ddof=1) * np.sqrt(3)
    assert targets.loc[i, "ex_ante_volatility_scale_h3"] == pytest.approx(expected_scale)
    predicted = np.array([0.5, -0.25])
    scale = np.array([0.02, 0.04])
    np.testing.assert_allclose(invert_volatility_normalized_forecast(predicted, scale), [0.01, -0.01])


def test_volatility_baselines_use_only_pre_origin_returns():
    log_returns = np.array([.01, -.02, .005, .03, -.01, .02, -.015, .004, .05, -.03])
    close = np.exp(np.r_[5.0, 5.0 + np.cumsum(log_returns)])
    forecasts = volatility_baseline_forecasts(close, 3, rolling_window=4)
    origin = 7
    observed = log_returns[:origin - 1]
    assert forecasts.loc[origin, "persistence_volatility_forecast"] == pytest.approx(
        np.sqrt(np.sum(observed[-3:] ** 2))
    )
    assert forecasts.loc[origin, "rolling_volatility_forecast"] == pytest.approx(
        np.std(observed[-4:], ddof=1) * np.sqrt(3)
    )
    variance = observed[0] ** 2
    for value in observed[1:]:
        variance = .94 * variance + .06 * value**2
    assert forecasts.loc[origin, "ewma_volatility_forecast"] == pytest.approx(np.sqrt(variance * 3))
    modified_future = close.copy()
    modified_future[origin + 1:] *= np.exp(np.linspace(.1, .5, len(close) - origin - 1))
    changed = volatility_baseline_forecasts(modified_future, 3, rolling_window=4)
    for column in ("persistence_volatility_forecast", "rolling_volatility_forecast", "ewma_volatility_forecast"):
        assert changed.loc[origin, column] == pytest.approx(forecasts.loc[origin, column])
    assert forecasts.loc[origin, "future_realized_volatility"] != pytest.approx(
        changed.loc[origin, "future_realized_volatility"]
    )


def test_calibration_fits_on_separate_calibration_rows_and_applies_frozen_mapping():
    pred = np.linspace(-0.01, 0.01, 100)
    actual = 0.0004 + 1.7 * pred
    linear = fit_linear_calibrator(actual[:80], pred[:80])
    shrunk = fit_shrinkage_calibrator(actual[:80], pred[:80], prior_strength=20)
    scaled = fit_variance_scaler(actual[:80], pred[:80])
    assert linear["slope"] == pytest.approx(1.7)
    assert shrunk["slope"] < linear["slope"]
    eval_prediction = pred[80:]
    calibrated = apply_calibrator(eval_prediction, linear)
    np.testing.assert_allclose(calibrated, actual[80:])
    assert scaled["n_calibration"] == 80


def test_task_specific_forecast_metrics_and_baselines():
    actual = np.array([1, 0, 1, 1, 0, 1], dtype=float)
    probability = np.array([.8, .2, .7, .6, .4, .9])
    metrics = classification_forecast_metrics(actual, probability)
    assert metrics["log_loss"] < metrics["always_positive_brier_score"] + 1.0
    assert metrics["directional_accuracy"] == pytest.approx(1.0)
    assert metrics["always_positive_accuracy"] == pytest.approx(4 / 6)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert len(classification_reliability(actual, probability, bins=3)) == 3

    rv = volatility_forecast_metrics([.1, .2, .3], [.11, .19, .31])
    assert rv["volatility_rmse"] < .02
    assert np.isfinite(rv["qlike"])

    quantiles = quantile_forecast_metrics(
        [0., 1., 2., 3.],
        {.05: [-1., 0., 1., 2.], .5: [0., 1., 2., 3.], .95: [1., 2., 3., 4.]},
    )
    assert set(quantiles["quantile"]) == {.05, .5, .95}
    assert quantiles["interval_5_95_coverage"].notna().all()

    reg = return_forecast_metrics([-1., 0., 1.], [-.5, .1, .6], historical_mean_forecast=0.25)
    assert reg["forecast_to_actual_dispersion_ratio"] < 1
    assert reg["historical_mean_rmse"] == pytest.approx(np.sqrt(np.mean((np.array([-1., 0., 1.]) - .25) ** 2)))
    assert np.isnan(return_forecast_metrics([-1., 0., 1.], [-.5, .1, .6])["historical_mean_rmse"])
    q = conditional_return_by_prediction_quantile(np.arange(20), np.arange(20), bins=4)
    assert q.mean_actual_return.is_monotonic_increasing


def test_training_derived_regime_cuts_and_target_distribution_summary():
    training = np.linspace(.001, .02, 100)
    thresholds = fit_volatility_regime_thresholds(training)
    labels = apply_volatility_regimes([.0005, .01, .03, np.nan], thresholds)
    assert labels.tolist() == ["low_volatility", "medium_volatility", "high_volatility", "unavailable"]
    summary = target_distribution_summary(np.sin(np.arange(300) / 10) * .01, label="raw_h1")
    assert summary["n"] == 300
    assert summary["q0.5"] == pytest.approx(0.0, abs=1e-3)
    assert "absolute_return_autocorrelation_lag_1" in summary
    by_regime = return_metrics_by_regime(
        [.01, -.02, .03, .04], [.005, -.01, .02, .01],
        ["low_volatility", "low_volatility", "high_volatility", "high_volatility"],
        historical_mean_forecast=.001,
    )
    assert by_regime.n.sum() == 4
    assert set(by_regime.regime) == {"low_volatility", "high_volatility"}


def test_target_distribution_tables_use_strict_development_targets_only(tmp_path):
    returns = .01 * np.sin(np.arange(150) / 5) + .002 * np.cos(np.arange(150) / 11)
    close = np.exp(np.r_[5.0, 5.0 + np.cumsum(returns)])
    summary, autocorrelation = target_distribution_tables(
        close, boundary=100, horizons=(1, 5, 20), volatility_window=5,
    )
    assert set(summary.segment) == {"development", "early", "middle", "late"}
    assert set(summary.horizon) == {1, 5, 20}
    assert ((summary.origin_end_exclusive - 1 + summary.horizon) < 100).all()
    assert (summary.strict_boundary == 100).all()
    assert len(autocorrelation) == len(summary)
    output = tmp_path / "dist"
    paths = write_target_distribution_artifacts(
        close, output, boundary=100, horizons=(1, 5, 20), volatility_window=5,
    )
    first_bytes = {key: path.read_bytes() for key, path in paths.items()}
    write_target_distribution_artifacts(
        close, output, boundary=100, horizons=(1, 5, 20), volatility_window=5,
    )
    assert first_bytes == {key: path.read_bytes() for key, path in paths.items()}
    assert {path.name for path in paths.values()} == {
        "target_distribution_summary.csv", "target_autocorrelation.csv",
    }
