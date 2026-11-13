"""Synthetic software-only checks for the Phase 83 price tournament path."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.eda.features.benchmark.eligibility import EligibilityEvidence
from quant.eda.features.benchmark.evaluation import compute_price_metrics, reconstruct_price_levels
from quant.eda.features.benchmark.models import build_model_adapter
from quant.eda.features.benchmark.runner import run_experiment


def test_allowlisted_return_adapters_fit_consistently_on_synthetic_data():
    X = pd.DataFrame({"intercept_only_constant": np.ones(48)})
    y = 0.01 * np.sin(np.arange(48, dtype=float))
    names = ["last_close_zero_return", "elastic_net", "random_forest", "lightgbm"]
    models = [build_model_adapter(name, **(
        {"n_estimators": 12, "min_samples_leaf": 2, "max_depth": 3}
        if name == "random_forest" else
        {"n_estimators": 12, "min_child_samples": 2, "max_depth": 3}
        if name == "lightgbm" else {}
    )) for name in names]
    for model in models:
        model.fit(X.iloc[:36], y[:36], target_type="continuous")
        result = model.predict(X.iloc[36:])
        assert result.shape == (12,)
        assert np.isfinite(result).all()
    assert np.array_equal(models[0].predict(X.iloc[36:]), np.zeros(12))
    assert models[-1].get_config()["installed_version"].startswith("4.7")
    # This constant input is only the runner's nonempty-schema placeholder.
    assert X["intercept_only_constant"].nunique() == 1


def test_reconstructs_quoted_prices_and_computes_price_metrics():
    origin = np.array([100.0, 200.0])
    y_true = np.log(np.array([103.0, 198.0]) / origin)
    y_pred = np.log(np.array([102.0, 201.0]) / origin)
    assert np.allclose(reconstruct_price_levels(origin, y_true), [103.0, 198.0])
    scores = compute_price_metrics(origin, y_true, y_pred)
    assert scores["price_mae"] == pytest.approx(2.0)
    assert scores["price_rmse"] == pytest.approx(np.sqrt(5.0))
    with pytest.raises(ValueError, match="strictly positive"):
        reconstruct_price_levels([0.0], [0.0])


def test_runner_emits_optional_price_metrics_and_prediction_artifact(tmp_path: Path):
    n = 80
    timestamps = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    cutoff = timestamps + pd.Timedelta(minutes=1)
    features = pd.DataFrame({
        "dataset_id": "software_test.synthetic_market_prices", "instrument_id": "SYNTHETIC_X",
        "source_snapshot_id": "synthetic-snapshot", "observation_timestamp": timestamps,
        "availability_status": "HISTORICAL_DESCRIPTIVE_ONLY", "available_at": cutoff,
        "prediction_cutoff": cutoff, "intercept_only_constant": np.ones(n),
    })
    features.attrs.update(source_classification="SOFTWARE_TEST_ONLY",
                          database_snapshot_id="synthetic-snapshot")
    close = 100.0 * np.exp(np.cumsum(0.001 * np.sin(np.arange(n))))
    protocol_path = Path("research/benchmarks/phase72/benchmark_runner_specification.json")
    protocol_hash = hashlib.sha256((Path(__file__).resolve().parents[2] / protocol_path).read_bytes()).hexdigest()
    spec = {
        "schema_version": 1, "experiment_id": "synthetic-price-path",
        "dataset_id": "software_test.synthetic_market_prices", "instrument_id": "SYNTHETIC_X",
        "source_snapshot_id": "synthetic-snapshot", "source_snapshot_dir": "unused",
        "source_classification": "SOFTWARE_TEST_ONLY", "source_id": "synthetic-source",
        "research_mode": {"mode": "SOFTWARE_TEST_ONLY"},
        "feature_ids": ["intercept_only_constant"],
        "target": {"protocol_id": "market_forward_log_return", "protocol_path": str(protocol_path),
                   "protocol_sha256": protocol_hash, "target_column": "target",
                   "target_type": "continuous", "horizon_rows": 1, "metrics": ["mae", "rmse"],
                   "origin_close_column": "origin_close", "price_metrics": ["price_mae", "price_rmse"],
                   "price_reconstruction": "origin_close_times_exp_target"},
        "temporal_columns": {"observation_time": "observation_timestamp",
                             "feature_available_at": "available_at", "prediction_cutoff": "prediction_cutoff",
                             "target_interval_start": "target_interval_start",
                             "target_realization": "target_realization_time",
                             "label_available_at": "label_available_at"},
        "split": {"n_splits": 1, "min_train_size": 30, "test_size": 10,
                  "embargo_observations": 1, "test_exposure_status": "SOFTWARE_TEST_ONLY"},
        "preprocessing": {"scale": True}, "model": {"adapter_id": "last_close_zero_return", "config": {}},
        "execution_default": "dry_run",
    }

    def build_targets(frame, _spec):
        origins = close[:len(frame)]
        future = np.r_[close[1:], close[-1]]
        fc = pd.DatetimeIndex(frame["prediction_cutoff"])
        result = pd.DataFrame({"prediction_cutoff": fc,
            "target_interval_start": fc + pd.Timedelta(hours=1),
            "target_realization_time": fc + pd.Timedelta(hours=2),
            "label_available_at": fc + pd.Timedelta(hours=3),
            "target": np.log(future / origins), "origin_close": origins}, index=frame.index)
        result.attrs["source_classification"] = "SOFTWARE_TEST_ONLY"
        return result

    with pytest.raises(ValueError, match="does not accept caller-provided data suppliers"):
        run_experiment(spec, EligibilityEvidence(dataset_id=spec["dataset_id"]), mode="software_test",
            load_features=lambda _: features.copy(), build_targets=build_targets,
            artifact_dir=tmp_path / "rejected-suppliers")
    result = run_experiment(spec, EligibilityEvidence(dataset_id=spec["dataset_id"]), mode="software_test",
        artifact_dir=tmp_path / "synthetic-only")
    assert result["status"] == "SOFTWARE_TEST_ONLY"
    assert all({"price_mae", "price_rmse"} <= set(fold["metrics"]) for fold in result["folds"])
    assert all({"return_mae", "return_rmse", "directional_accuracy",
                "return_mae_relative_improvement_vs_zero_return",
                "price_mae_relative_improvement_vs_zero_return"} <= set(fold["metrics"])
               for fold in result["folds"])
    assert result["fold_stability"]["price_mae"]["selection_scope"] == "VALIDATION_ONLY"
    predictions = pd.read_csv(result["artifacts"]["predictions_path"])
    assert {"origin_close", "price_actual", "price_predicted"} <= set(predictions.columns)
    targets = pd.read_csv(tmp_path / "synthetic-only" / "targets.csv")
    assert "origin_close" in targets
    assert (tmp_path / "synthetic-only" / "experiment_manifest.json").exists()
