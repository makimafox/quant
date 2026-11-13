"""Synthetic-only Phase 79 adapter/model experiment verification."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import hashlib
from pathlib import Path

from quant.eda.features.benchmark.eligibility import EligibilityEvidence
from quant.eda.features.benchmark.evaluation import compute_metrics
from quant.eda.features.benchmark.models import EWMAVolatilityAdapter
from quant.eda.features.benchmark.runner import run_experiment
from research.quant.phase79.model_experiments import (
    HORIZONS, MODEL_IDS, SEED, _target_and_features, _require_positive_forecasts,
    make_synthetic_series, run_synthetic_experiment,
)


def test_forward_volatility_target_matches_independent_oracle_and_boundaries():
    series = make_synthetic_series(240)
    frame, target = _target_and_features(series, 5)
    returns = series.returns
    for j in (0, 20, len(frame) - 1):
        origin = int(frame.iloc[j].origin)
        expected = np.sqrt(sum(float(returns[k] ** 2) for k in range(origin + 1, origin + 6)))
        assert target[j] == pytest.approx(expected, rel=1e-14)
    assert int(frame.iloc[-1].origin) == len(returns) - 6
    assert np.all(frame.lagged_target.to_numpy() > 0)


def test_qlike_matches_independent_positive_domain_oracle():
    truth = np.array([0.0, 0.2, 0.7])
    forecast = np.array([0.1, 0.3, 0.5])
    scores = compute_metrics(truth, forecast, "continuous_nonnegative")
    expected = np.mean([np.log(f * f) + y * y / (f * f) for y, f in zip(truth, forecast)])
    assert scores["qlike"] == pytest.approx(expected, rel=1e-14)
    with pytest.raises(ValueError, match="strictly positive"):
        compute_metrics(truth, np.array([0.1, 0.0, 0.5]), "continuous_nonnegative")


def test_ewma_update_timing_uses_only_training_targets():
    X_train = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    X_eval = pd.DataFrame({"x": [4.0, 5.0]})
    model = EWMAVolatilityAdapter(alpha=0.25).fit(
        X_train, [0.2, 0.4, 0.8], target_type="continuous_nonnegative"
    )
    # Independent recurrence: the first training label initializes state;
    # each later training label updates it. Evaluation labels are unavailable.
    level = 0.2
    level = 0.25 * 0.4 + 0.75 * level
    level = 0.25 * 0.8 + 0.75 * level
    assert np.allclose(model.predict(X_eval), [level, level])


def test_qlike_domain_rejects_invalid_forecasts_without_clipping():
    with pytest.raises(ValueError, match="nonpositive"):
        _require_positive_forecasts(np.array([0.01, 0.0]), model="ridge", horizon=1)
    with pytest.raises(ValueError, match="nonpositive"):
        _require_positive_forecasts(np.array([-0.01]), model="ridge", horizon=5)


def test_horizon_results_have_predictions_metrics_and_replay_hash():
    first = run_synthetic_experiment(n=360, seed=41)
    replay = run_synthetic_experiment(n=360, seed=41)
    assert first["result_sha256"] == replay["result_sha256"]
    assert first["classification"] == "SYNTHETIC_SOFTWARE_TEST_ONLY"
    for horizon in HORIZONS:
        result = first["horizons"][str(horizon)]
        assert set(result["models"]) == set(MODEL_IDS)
        for record in result["models"].values():
            assert len(record["predictions"]) == 120
            assert set(record["mean_metrics"]) == {"qlike", "mae", "rmse"}
            assert all(row["y_pred"] > 0 for row in record["predictions"])
            # Independent scalar oracle for QLIKE from the exported per-origin
            # values; do not call the production metric implementation here.
            rows = record["predictions"]
            oracle_fold_scores = []
            for fold_id in range(4):
                fold_rows = [row for row in rows if row["fold"] == fold_id]
                oracle_fold_scores.append(sum(
                    np.log(row["y_pred"] ** 2) + row["y_true"] ** 2 / row["y_pred"] ** 2
                    for row in fold_rows
                ) / len(fold_rows))
            oracle = sum(oracle_fold_scores) / len(oracle_fold_scores)
            assert record["mean_metrics"]["qlike"] == pytest.approx(oracle, rel=1e-12)
        ablations = result["ridge_feature_ablation"]
        assert set(ablations) == {"all", "without_return_lags", "without_realized_volatility", "without_calendar"}
        assert all(len(item["fold_metrics"]) == 4 for item in ablations.values())
        ridge_origins = {row["origin"] for row in result["models"]["ridge"]["predictions"]}
        for ablation in ablations.values():
            assert {row["origin"] for row in ablation["predictions"]} == ridge_origins


def _runner_spec(horizon: int, model: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    n = 180
    series = make_synthetic_series(n + horizon, SEED)
    times = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    cutoff = times + pd.Timedelta(hours=23)
    lagged = np.zeros(n)
    for i in range(1, n):
        lagged[i] = np.sqrt(sum(series.returns[k] ** 2 for k in range(max(0, i - horizon + 1), i + 1)))
    features = pd.DataFrame({
        "dataset_id": "synthetic.phase79", "instrument_id": "SYNTHETIC_XAUUSD",
        "source_snapshot_id": "synthetic-fixture-v1", "observation_timestamp": times,
        "availability_status": "SOFTWARE_TEST_ONLY", "available_at": cutoff,
        "prediction_cutoff": cutoff, "lagged_target": np.maximum(lagged, 1e-8),
        "return_feature": np.roll(series.returns[:n], 1),
    })
    features.loc[0, "return_feature"] = 0.0
    features.attrs.update({"source_classification": "SOFTWARE_TEST_ONLY",
                           "database_snapshot_id": "synthetic-fixture-v1"})
    # Future realized-volatility labels are computed only from the explicitly
    # synthetic fixture; timestamps make their look-ahead interval explicit.
    y = np.array([np.sqrt(sum(series.returns[k] ** 2 for k in range(i + 1, i + horizon + 1)))
                  for i in range(n)])
    start = cutoff + pd.Timedelta(minutes=1)
    end = start + pd.to_timedelta(horizon, unit="D")
    targets = pd.DataFrame({
        "prediction_cutoff": cutoff, "target_interval_start": start,
        "target_realization_time": end, "label_available_at": end,
        "target": y,
    })
    targets.attrs["source_classification"] = "SOFTWARE_TEST_ONLY"
    spec = {
        "schema_version": 1, "experiment_id": f"phase79-synthetic-{model}-h{horizon}",
        "dataset_id": "synthetic.phase79", "instrument_id": "SYNTHETIC_XAUUSD",
        "source_snapshot_id": "synthetic-fixture-v1", "source_snapshot_dir": "unused-synthetic-fixture",
        "source_classification": "SOFTWARE_TEST_ONLY", "source_id": "synthetic-phase79",
        "feature_ids": ["lagged_target", "return_feature"],
        "target": {"target_type": "continuous_nonnegative", "horizon_rows": horizon,
                   "target_column": "target", "metrics": ["qlike", "mae", "rmse"]},
        "temporal_columns": {"observation_time": "observation_timestamp", "feature_available_at": "available_at",
                             "prediction_cutoff": "prediction_cutoff", "target_interval_start": "target_interval_start",
                             "target_realization": "target_realization_time", "label_available_at": "label_available_at"},
        "split": {"n_splits": 2, "min_train_size": 40, "test_size": 20,
                  "embargo_observations": horizon, "test_exposure_status": "SOFTWARE_TEST_ONLY"},
        "model": {"adapter_id": model, "config": {"random_seed": SEED, **({"alpha": 0.06} if model == "ewma_volatility" else {})}},
        "preprocessing": {"scale": True}, "execution_default": "dry_run",
        "research_mode": {"mode": "SOFTWARE_TEST_ONLY"},
    }
    return spec, features, targets


@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("model", MODEL_IDS)
def test_existing_phase72_runner_executes_software_fixtures(horizon: int, model: str):
    spec, features, targets = _runner_spec(horizon, model)
    spec["dataset_id"] = "software_test.synthetic_market_prices"
    result = run_experiment(
        spec, EligibilityEvidence(dataset_id=spec["dataset_id"]), mode="software_test",
    )
    assert result["status"] == "SOFTWARE_TEST_ONLY"
    assert result["target_construction_performed"] is True
    assert result["model_fit_performed"] is True
    assert result["validation_fold_count"] == 2
    assert all(fold["evaluation_status"] == "SOFTWARE_TEST_ONLY" for fold in result["folds"])


def test_empirical_runner_rejects_unauthorized_synthetic_supplier_before_invocation():
    spec, _, _ = _runner_spec(5, "ridge")
    protocol = Path("research/benchmarks/phase72/benchmark_runner_specification.json")
    protocol_hash = hashlib.sha256(protocol.read_bytes()).hexdigest()
    spec["target"].update({"protocol_id": "market_forward_log_return", "protocol_path": str(protocol),
                           "protocol_sha256": protocol_hash})
    calls = {"features": 0, "targets": 0}

    def forbidden_features(_):
        calls["features"] += 1
        raise AssertionError("unauthorized supplier was invoked")

    def forbidden_targets(*_):
        calls["targets"] += 1
        raise AssertionError("unauthorized target builder was invoked")

    result = run_experiment(
        spec, EligibilityEvidence(dataset_id=spec["dataset_id"]), mode="empirical",
        load_features=forbidden_features, build_targets=forbidden_targets,
    )
    assert result["status"] == "EMPIRICAL_EXECUTION_BLOCKED"
    assert result["target_construction_performed"] is False
    assert result["model_fit_performed"] is False
    assert result["data_supplier_invoked"] is False
    assert calls == {"features": 0, "targets": 0}

