"""Standardized Ridge fitting and saved-artifact inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _ridge_fit_predict(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_predict: pd.DataFrame,
    alpha: float = 10.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit standardized Ridge on complete features; scaling uses fit rows only."""
    train = x_train.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    predict = x_predict.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    train_values = train.to_numpy(float)
    predict_values = predict.to_numpy(float)
    if not np.isfinite(train_values).all() or not np.isfinite(predict_values).all():
        raise ValueError(
            "Ridge input features must be complete; filter incomplete rows before fitting"
        )
    means = train_values.mean(axis=0)
    scales = train_values.std(axis=0)
    scales[scales == 0] = 1.0
    train_values = (train_values - means) / scales
    predict_values = (predict_values - means) / scales
    train_values = np.column_stack([np.ones(len(train_values)), train_values])
    predict_values = np.column_stack([np.ones(len(predict_values)), predict_values])
    penalty = np.eye(train_values.shape[1]) * alpha
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(
        train_values.T @ train_values + penalty, train_values.T @ y_train
    )
    return predict_values @ coefficients, {
        "feature_order": list(train.columns),
        "standardization_mean": means.tolist(),
        "standardization_scale": scales.tolist(),
        "coefficients_with_intercept": coefficients.tolist(),
        "alpha": alpha,
    }


def predict_ridge_from_artifact(
    model_path: str | Path, features: pd.DataFrame
) -> np.ndarray:
    """Load a saved Ridge preprocessing/model state and generate forecasts."""
    state = json.loads(Path(model_path).read_text(encoding="utf-8"))
    columns = state.get("feature_order", [])
    if not columns or not set(columns).issubset(features.columns):
        raise ValueError(
            "inference frame does not contain the saved Ridge feature columns"
        )
    frame = features.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    values = frame.to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(
            "Ridge inference features must be complete; missing values are not imputed"
        )
    means = np.asarray(state["standardization_mean"], dtype=float)
    scales = np.asarray(state["standardization_scale"], dtype=float)
    coefficients = np.asarray(state["coefficients_with_intercept"], dtype=float)
    if (
        values.shape[1] != len(means)
        or len(scales) != len(means)
        or len(coefficients) != len(means) + 1
        or (scales == 0).any()
    ):
        raise ValueError(
            "saved Ridge artifact has inconsistent preprocessing dimensions"
        )
    standardized = (values - means) / scales
    return np.column_stack([np.ones(len(standardized)), standardized]) @ coefficients
