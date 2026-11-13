"""Software-only model and evaluation checks for the Phase 85 price path."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.eda.features.benchmark.evaluation import (
    compute_baseline_relative_improvement,
    compute_return_diagnostics,
    compute_price_metrics,
)
from quant.eda.features.benchmark.models import build_model_adapter
from research.quant.phase82.price_targets import forward_log_return_targets


@pytest.mark.parametrize("horizon", [1, 5, 20])
def test_synthetic_price_targets_align_origin_and_future_close(horizon: int):
    closes = np.linspace(1800.0, 1900.0, 31) ** 1.01
    targets, origins = forward_log_return_targets(closes, horizon)
    assert np.array_equal(origins, np.arange(len(closes) - horizon))
    assert targets[0] == pytest.approx(np.log(closes[horizon] / closes[0]))
    assert targets[-1] == pytest.approx(np.log(closes[-1] / closes[-horizon - 1]))


def test_allowlisted_price_models_fit_and_predict_synthetic_returns():
    rows = np.arange(72, dtype=float)
    features = pd.DataFrame({
        "trend": rows / 72.0,
        "cycle": np.sin(rows / 5.0),
        "cycle_2": np.cos(rows / 8.0),
    })
    target = 0.006 * features["trend"].to_numpy() + 0.002 * features["cycle"].to_numpy()
    adapters = [
        build_model_adapter("last_close_zero_return"),
        build_model_adapter("training_mean"),
        build_model_adapter("ridge", alpha=0.1),
        build_model_adapter("elastic_net", alpha=0.001, max_iter=2000),
        build_model_adapter("random_forest", n_estimators=12, max_depth=3,
                            min_samples_leaf=2, max_features=0.8),
        build_model_adapter("lightgbm", n_estimators=12, max_depth=3,
                            num_leaves=7, min_child_samples=2),
    ]
    train = slice(0, 56)
    evaluation = slice(56, None)
    for adapter in adapters:
        adapter.fit(features.iloc[train], target[train], target_type="continuous")
        prediction = adapter.predict(features.iloc[evaluation])
        assert prediction.shape == (16,)
        assert np.isfinite(prediction).all()
    assert np.array_equal(adapters[0].predict(features.iloc[evaluation]), np.zeros(16))
    assert np.allclose(adapters[1].predict(features.iloc[evaluation]), target[train].mean())


def test_return_diagnostics_and_price_metrics_have_distinct_units():
    origin = np.array([100.0, 100.0])
    actual_price = np.array([102.0, 98.0])
    predicted_price = np.array([101.0, 99.0])
    y_true = np.log(actual_price / origin)
    y_pred = np.log(predicted_price / origin)

    diagnostics = compute_return_diagnostics(y_true, y_pred)
    price_metrics = compute_price_metrics(origin, y_true, y_pred)

    assert diagnostics["directional_accuracy"] == 1.0
    assert diagnostics["forecast_bias"] == pytest.approx(float(np.mean(y_pred - y_true)))
    assert price_metrics["price_mae"] == pytest.approx(1.0)
    assert price_metrics["price_rmse"] == pytest.approx(1.0)
    assert compute_baseline_relative_improvement(2.0, 1.0) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("baseline", "candidate"),
    [(0.0, 0.1), (-1.0, 0.1), (1.0, -0.1), (np.nan, 0.1), (1.0, np.inf)],
)
def test_baseline_relative_improvement_rejects_invalid_error_metrics(baseline, candidate):
    with pytest.raises(ValueError):
        compute_baseline_relative_improvement(baseline, candidate)


def test_return_diagnostics_reject_empty_or_misaligned_arrays():
    with pytest.raises(ValueError, match="aligned"):
        compute_return_diagnostics([0.01], [0.01, 0.02])
    with pytest.raises(ValueError, match="finite"):
        compute_return_diagnostics([0.01, np.nan], [0.01, 0.02])
