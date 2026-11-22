"""Model fitting and direction calibration adapters for unified research."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quant.models.kernel.nadaraya_watson import GaussianNadarayaWatsonRegressor
from quant.models.research_pipeline import _fit_predict


QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.95)


def _fit_ridge_predict(
    x: pd.DataFrame,
    y: np.ndarray,
    fit_rows: np.ndarray,
    tune_rows: np.ndarray,
    test_rows: np.ndarray,
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from quant.models.feature_importance import _fit_ridge

    started = time.perf_counter()
    fit_prediction, state = _fit_ridge(
        x.iloc[fit_rows],
        y[fit_rows],
        x.iloc[np.r_[tune_rows, test_rows]],
        alpha=alpha,
    )
    elapsed = time.perf_counter() - started
    return (
        fit_prediction[: len(tune_rows)],
        fit_prediction[len(tune_rows) :],
        {
            "model": "ridge",
            "alpha": alpha,
            "training_seconds": elapsed,
            "fit_rows": int(len(fit_rows)),
            "tuning_rows": int(len(tune_rows)),
            "feature_order": state.get("feature_order", []),
            "state": state,
        },
    )


def _fit_kernel_predict(
    x: pd.DataFrame,
    y: np.ndarray,
    fit_rows: np.ndarray,
    tune_rows: np.ndarray,
    test_rows: np.ndarray,
    *,
    bandwidth_candidates: tuple[float, ...],
    model_path: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Select Gaussian-kernel bandwidth on inner tuning rows only."""
    started = time.perf_counter()
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    fit_x = imputer.fit_transform(x.iloc[fit_rows])
    tune_x = imputer.transform(x.iloc[tune_rows])
    test_x = imputer.transform(x.iloc[test_rows])
    if not bandwidth_candidates or any(
        not np.isfinite(b) or b <= 0 for b in bandwidth_candidates
    ):
        raise ValueError("kernel bandwidth candidates must be finite and positive")
    selection: list[
        tuple[float, float, GaussianNadarayaWatsonRegressor, np.ndarray]
    ] = []
    for bandwidth in bandwidth_candidates:
        estimator = GaussianNadarayaWatsonRegressor(bandwidth=float(bandwidth)).fit(
            fit_x,
            y[fit_rows],
        )
        tune_prediction = estimator.predict(tune_x)
        rmse = float(np.sqrt(np.mean(np.square(tune_prediction - y[tune_rows]))))
        selection.append((rmse, float(bandwidth), estimator, tune_prediction))
    rmse, bandwidth, estimator, tune_prediction = min(
        selection, key=lambda item: (item[0], item[1])
    )
    test_prediction = estimator.predict(test_x)
    from joblib import dump

    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump(
        {"imputer": imputer, "estimator": estimator, "feature_order": list(x.columns)},
        model_path,
    )
    details = {
        "model": "gaussian_nadaraya_watson",
        "bandwidth": bandwidth,
        "bandwidth_candidates": list(map(float, bandwidth_candidates)),
        "inner_tuning_rmse_by_bandwidth": {
            str(b): score for score, b, _, _ in selection
        },
        "inner_tuning_rmse": rmse,
        "training_seconds": time.perf_counter() - started,
        "fit_rows": int(len(fit_rows)),
        "tuning_rows": int(len(tune_rows)),
        "feature_order": list(x.columns),
        "imputer_statistics": imputer.statistics_.tolist(),
        "model_artifact": model_path.name,
    }
    return tune_prediction, test_prediction, details


def _fit_autogluon_predict(
    x: pd.DataFrame,
    y: np.ndarray,
    fit_rows: np.ndarray,
    tune_rows: np.ndarray,
    test_rows: np.ndarray,
    *,
    output_dir: Path,
    time_limit: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    tune_pred, test_pred, details = _fit_predict(
        "autogluon",
        x,
        y,
        fit_rows,
        tune_rows,
        test_rows,
        model_dir=output_dir,
        time_limit=time_limit,
    )
    return (
        tune_pred,
        test_pred,
        {
            **details,
            "training_seconds": time.perf_counter() - started,
            "fit_rows": int(len(fit_rows)),
            "tuning_rows": int(len(tune_rows)),
        },
    )


def _fit_logistic_predict(
    x: pd.DataFrame,
    y: np.ndarray,
    fit_rows: np.ndarray,
    tune_rows: np.ndarray,
    test_rows: np.ndarray,
    *,
    c: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    labels = y[fit_rows].astype(int)
    prevalence = float(labels.mean())
    if len(np.unique(labels)) < 2:
        return (
            np.full(len(tune_rows), prevalence),
            np.full(len(test_rows), prevalence),
            {
                "model": "logistic_regression",
                "status": "ONE_CLASS_FIT_PREVALENCE_FALLBACK",
                "training_seconds": time.perf_counter() - started,
                "fit_rows": int(len(fit_rows)),
                "prevalence": prevalence,
            },
        )
    estimator = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000, class_weight=None, random_state=1729),
    )
    estimator.fit(x.iloc[fit_rows], labels)
    tune_probability = estimator.predict_proba(x.iloc[tune_rows])[:, 1]
    test_probability = estimator.predict_proba(x.iloc[test_rows])[:, 1]
    return (
        tune_probability,
        test_probability,
        {
            "model": "logistic_regression",
            "C": c,
            "training_seconds": time.perf_counter() - started,
            "fit_rows": int(len(fit_rows)),
            "tuning_rows": int(len(tune_rows)),
            "prevalence": prevalence,
        },
    )


def _fit_quantiles(
    x: pd.DataFrame,
    y: np.ndarray,
    fit_rows: np.ndarray,
    tune_rows: np.ndarray,
    test_rows: np.ndarray,
) -> tuple[dict[float, np.ndarray], dict[float, np.ndarray], list[dict[str, Any]]]:
    tune_predictions: dict[float, np.ndarray] = {}
    test_predictions: dict[float, np.ndarray] = {}
    details = []
    for quantile in QUANTILES:
        started = time.perf_counter()
        estimator = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            GradientBoostingRegressor(
                loss="quantile",
                alpha=quantile,
                n_estimators=100,
                max_depth=2,
                learning_rate=0.05,
                random_state=1729,
            ),
        )
        estimator.fit(x.iloc[fit_rows], y[fit_rows])
        tune_predictions[quantile] = estimator.predict(x.iloc[tune_rows])
        test_predictions[quantile] = estimator.predict(x.iloc[test_rows])
        details.append(
            {
                "model": "gradient_boosting_quantile",
                "quantile": quantile,
                "training_seconds": time.perf_counter() - started,
                "fit_rows": int(len(fit_rows)),
                "tuning_rows": int(len(tune_rows)),
                "n_estimators": 100,
                "max_depth": 2,
                "learning_rate": 0.05,
                "random_state": 1729,
            }
        )
    return tune_predictions, test_predictions, details


def _calibrated_direction(
    tune_probability: np.ndarray,
    test_probability: np.ndarray,
    tune_actual: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    clipped = np.clip(tune_probability, 1e-6, 1 - 1e-6)
    if len(np.unique(tune_actual)) < 2:
        return np.clip(test_probability, 1e-6, 1 - 1e-6), {
            "method": "unavailable_one_class_tuning"
        }
    tune_logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = LogisticRegression(C=1.0, max_iter=2000, random_state=1729)
    model.fit(tune_logits, tune_actual.astype(int))
    test = np.clip(test_probability, 1e-6, 1 - 1e-6)
    test_logits = np.log(test / (1 - test)).reshape(-1, 1)
    return model.predict_proba(test_logits)[:, 1], {
        "method": "platt_logistic_on_inner_predictions",
        "calibration_rows": int(len(tune_actual)),
        "C": 1.0,
    }
