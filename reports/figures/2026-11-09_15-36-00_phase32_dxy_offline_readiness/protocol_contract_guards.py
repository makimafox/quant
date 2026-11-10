"""Minimal pure fail-closed guards for a later DXY offline execution.

These guards construct no features/targets, fit no model, and calculate no
metrics. They encode the contracts around caller-provided arrays/keys only.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

EXPECTED_FEATURE_IDS = (
    "squared_return_lag1",
    "realized_variance_5_lag1",
    "realized_variance_20_lag1",
    "volatility_of_variance_20_lag1",
)


def validate_close_values(close: Sequence[float]) -> np.ndarray:
    values = np.asarray(close, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("close must be one-dimensional, finite, positive, and contain at least two rows")
    return values


def validate_feature_matrix(features: Sequence[Sequence[float]], feature_ids: Sequence[str]) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    ids = tuple(feature_ids)
    if ids != EXPECTED_FEATURE_IDS or len(set(ids)) != 4:
        raise ValueError("feature IDs/order do not match the frozen four-feature panel")
    if matrix.ndim != 2 or matrix.shape[1] != 4 or matrix.shape[0] == 0:
        raise ValueError("feature matrix must be nonempty rows by four frozen feature IDs")
    if not np.isfinite(matrix).all():
        raise ValueError("feature matrix contains missing or nonfinite values; imputation is prohibited")
    return matrix


def validate_variance_targets(targets: Sequence[float]) -> np.ndarray:
    values = np.asarray(targets, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("variance targets must be nonempty, finite, and nonnegative")
    return values


def validate_positive_forecasts(forecasts: Sequence[float]) -> np.ndarray:
    values = np.asarray(forecasts, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("variance forecasts must be nonempty, finite, and strictly positive")
    return values


def validate_unique_ordered_keys(keys: Sequence[tuple[str, int, int, str, str]]) -> None:
    if not keys:
        raise ValueError("paired result keys must not be empty")
    if len(set(keys)) != len(keys):
        raise ValueError("paired result keys must be unique")
    order = [(h, fold, origin, end) for _, h, fold, origin, end in keys]
    if order != sorted(order):
        raise ValueError("paired result keys must use frozen horizon/fold/origin/end order")
