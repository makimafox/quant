"""Synthetic-only Phase 79 rolling-origin model experiment.

This module exercises the existing Phase 72 adapters without loading warehouse
data. Its results are software checks only and must never be read as market
evidence. Inputs are generated from a fixed-seed heteroskedastic return process.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.features.benchmark.evaluation import compute_metrics
from quant.eda.features.benchmark.models import build_model_adapter
from quant.eda.features.benchmark.preprocessing import TrainOnlyPreprocessor


SEED = 79_042
HORIZONS = (1, 5, 20)
MODEL_IDS = ("training_mean", "persistence", "ewma_volatility", "ridge")
FAMILY_COLUMNS = {
    "return_lags": ("return_lag_0", "return_lag_1", "return_lag_2", "return_lag_3"),
    "realized_volatility": ("lagged_target", "rv_5", "rv_20"),
    "calendar": ("calendar_sin", "calendar_cos"),
}


@dataclass(frozen=True)
class SyntheticSeries:
    returns: np.ndarray
    source_classification: str = "SYNTHETIC_SOFTWARE_TEST_ONLY"


def make_synthetic_series(n: int = 720, seed: int = SEED) -> SyntheticSeries:
    """Create deterministic clustered volatility returns, never market data."""
    if type(n) is not int or n < 180:
        raise ValueError("synthetic series requires at least 180 observations")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    log_sigma = np.zeros(n)
    for i in range(1, n):
        log_sigma[i] = 0.94 * log_sigma[i - 1] + 0.10 * z[i - 1]
    sigma = 0.008 * np.exp(np.clip(log_sigma, -1.0, 1.0))
    return SyntheticSeries(returns=sigma * z)


def _target_and_features(series: SyntheticSeries, horizon: int) -> tuple[pd.DataFrame, np.ndarray]:
    if series.source_classification != "SYNTHETIC_SOFTWARE_TEST_ONLY":
        raise ValueError("synthetic experiment accepts only synthetic software fixtures")
    if horizon not in HORIZONS:
        raise ValueError(f"unsupported horizon: {horizon}")
    r = np.asarray(series.returns, dtype=float)
    n = len(r)
    origins = np.arange(20, n - horizon)
    frame = pd.DataFrame(index=origins)
    for lag in range(4):
        frame[f"return_lag_{lag}"] = r[origins - lag]
    frame["rv_5"] = np.sqrt(np.sum(np.stack([r[origins - j] ** 2 for j in range(5)]), axis=0))
    frame["rv_20"] = np.sqrt(np.sum(np.stack([r[origins - j] ** 2 for j in range(20)]), axis=0))
    frame["lagged_target"] = np.sqrt(np.sum(np.stack([
        r[origins - j] ** 2 for j in range(horizon)
    ]), axis=0))
    phase = 2 * np.pi * origins / 252.0
    frame["calendar_sin"], frame["calendar_cos"] = np.sin(phase), np.cos(phase)
    y = np.sqrt(np.sum(np.stack([r[origins + j] ** 2 for j in range(1, horizon + 1)]), axis=0))
    return frame.reset_index(names="origin"), y


def _rolling_folds(n: int, horizon: int, *, n_folds: int = 4, test_size: int = 30,
                   embargo: int = 2) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding origins with horizon purge and extra row embargo."""
    first_test = n - n_folds * test_size
    folds = []
    for fold in range(n_folds):
        start = first_test + fold * test_size
        test = np.arange(start, start + test_size)
        train = np.arange(0, start - horizon - embargo)
        if len(train) < 80:
            raise ValueError("insufficient train rows after purge and embargo")
        folds.append((train, test))
    return folds


def _require_positive_forecasts(values: np.ndarray, *, model: str, horizon: int) -> np.ndarray:
    """Enforce QLIKE's positive forecast domain without clipping predictions."""
    predictions = np.asarray(values, dtype=float)
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError(f"{model} produced a nonpositive or nonfinite volatility forecast at horizon {horizon}")
    return predictions


def run_synthetic_experiment(*, n: int = 720, seed: int = SEED) -> dict[str, Any]:
    """Run adapter comparison and deterministic feature-family ablations."""
    series = make_synthetic_series(n, seed)
    results: dict[str, Any] = {
        "classification": series.source_classification,
        "synthetic_seed": seed,
        "source_sha256": hashlib.sha256(series.returns.astype("<f8").tobytes()).hexdigest(),
        "metric_contract": {
            "primary": "qlike", "secondary": ["mae", "rmse"],
            "qlike": "mean(log(prediction^2) + truth^2 / prediction^2); strictly positive volatility forecasts",
            "prediction_domain": "forecasts must be finite and strictly positive; invalid model outputs fail the run without clipping",
        },
        "horizons": {},
    }
    for horizon in HORIZONS:
        X, y = _target_and_features(series, horizon)
        features = X.drop(columns="origin")
        folds = _rolling_folds(len(y), horizon)
        model_records: dict[str, dict[str, Any]] = {
            model: {"fold_metrics": [], "predictions": []} for model in MODEL_IDS
        }
        ablation_records: dict[str, Any] = {}
        ablation_sets = {
            "all": tuple(features.columns),
            **{f"without_{family}": tuple(c for c in features.columns if c not in columns)
               for family, columns in FAMILY_COLUMNS.items()},
        }
        for fold_number, (train, test) in enumerate(folds):
            if train[-1] >= test[0] - horizon - 2:
                raise AssertionError("purge/embargo gap was violated")
            fold_predictions: dict[str, np.ndarray] = {}
            for model_id in MODEL_IDS:
                cols = list(features.columns)
                if model_id == "persistence":
                    # The persistence adapter reads the explicitly lagged,
                    # positive horizon target. Scaling would alter its meaning.
                    fit_frame = features.iloc[train][cols].reset_index(drop=True)
                    test_frame = features.iloc[test][cols].reset_index(drop=True)
                else:
                    transformer = TrainOnlyPreprocessor(scale=True)
                    fit_x = transformer.fit_transform(features.iloc[train][cols])
                    test_x = transformer.transform(features.iloc[test][cols])
                    fit_frame = pd.DataFrame(fit_x, columns=cols)
                    test_frame = pd.DataFrame(test_x, columns=cols)
                cfg = {"random_seed": seed}
                if model_id == "ewma_volatility":
                    cfg["alpha"] = 0.06
                elif model_id == "ridge":
                    cfg["alpha"] = 1.0
                model = build_model_adapter(model_id, **cfg)
                model.fit(fit_frame, y[train], target_type="continuous_nonnegative")
                pred = _require_positive_forecasts(model.predict(test_frame), model=model_id, horizon=horizon)
                fold_predictions[model_id] = pred
                metrics = compute_metrics(y[test], pred, "continuous_nonnegative")
                model_records[model_id]["fold_metrics"].append(metrics)
                model_records[model_id]["predictions"].extend([
                    {"fold": fold_number, "origin": int(X.iloc[test[i]].origin),
                     "y_true": float(y[idx]), "y_pred": float(pred[i])}
                    for i, idx in enumerate(test)
                ])
            for name, cols_tuple in ablation_sets.items():
                cols = list(cols_tuple)
                transformer = TrainOnlyPreprocessor(scale=True)
                fit_x = transformer.fit_transform(features.iloc[train][cols])
                test_x = transformer.transform(features.iloc[test][cols])
                fit_frame = pd.DataFrame(fit_x, columns=cols)
                test_frame = pd.DataFrame(test_x, columns=cols)
                ridge = build_model_adapter("ridge", alpha=1.0, random_seed=seed)
                ridge.fit(fit_frame, y[train], target_type="continuous_nonnegative")
                pred = _require_positive_forecasts(ridge.predict(test_frame), model=f"ridge:{name}", horizon=horizon)
                ablation_records.setdefault(name, []).append({
                    "metrics": compute_metrics(y[test], pred, "continuous_nonnegative"),
                    "predictions": [
                        {"fold": fold_number, "origin": int(X.iloc[idx].origin),
                         "y_true": float(y[idx]), "y_pred": float(pred[i])}
                        for i, idx in enumerate(test)
                    ],
                })
        for model_id, record in model_records.items():
            record["mean_metrics"] = {
                metric: float(np.mean([fold[metric] for fold in record["fold_metrics"]]))
                for metric in ("qlike", "mae", "rmse")
            }
        results["horizons"][str(horizon)] = {
            "n_origins": len(y), "folds": len(folds), "models": model_records,
            "ridge_feature_ablation": {
                name: {
                    "mean_metrics": {metric: float(np.mean([fold["metrics"][metric] for fold in values]))
                                     for metric in ("qlike", "mae", "rmse")},
                    "fold_metrics": [fold["metrics"] for fold in values],
                    "predictions": [row for fold in values for row in fold["predictions"]],
                } for name, values in ablation_records.items()
            },
            "oracle": {
                "target_formula": "sqrt(sum of squared synthetic returns at origin+1 through origin+h)",
                "prediction_origin_count": sum(len(rec["predictions"]) for rec in model_records.values()) // len(MODEL_IDS),
                "first_origin": int(X.iloc[0].origin), "last_origin": int(X.iloc[-1].origin),
                "return_series_sha256": results["source_sha256"],
            },
        }
    canonical = json.dumps(results, sort_keys=True, separators=(",", ":"), allow_nan=False)
    results["result_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return results

