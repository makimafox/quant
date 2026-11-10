"""Variance-scale volatility forecasts and proper scoring utilities.

Inputs are explicit by fold: training targets must contain only purged training
labels, while each history row must contain only daily squared returns known by
that forecast origin. This module does not authenticate source clocks.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


DEFAULT_VARIANCE_FLOOR = 1e-12


def variance_baseline_forecasts(
    training_target_variance: Sequence[float],
    past_daily_variance_history: Sequence[Sequence[float]],
    *,
    horizon: int,
    rolling_window: int = 20,
    ewma_decay: float = 0.94,
    variance_floor: float = DEFAULT_VARIANCE_FLOOR,
) -> dict[str, np.ndarray]:
    """Create matched cumulative-variance forecasts for each evaluation origin.

    ``training_target_variance`` is the horizon-matched forward *sum* of
    squared log returns for training origins. Each history is daily squared
    returns strictly before its associated forecast origin. Daily persistence,
    rolling mean, and EWMA estimates are multiplied by ``horizon`` to match the
    cumulative target units. EWMA starts at the first supplied daily variance;
    its decay is fixed by protocol, not estimated on evaluation outcomes.
    """
    train = np.asarray(training_target_variance, dtype=float)
    if train.ndim != 1 or train.size == 0 or not np.isfinite(train).all() or (train < 0).any():
        raise ValueError("training_target_variance must be a nonempty finite nonnegative vector")
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if isinstance(rolling_window, bool) or not isinstance(rolling_window, (int, np.integer)) or rolling_window < 1:
        raise ValueError("rolling_window must be a positive integer")
    if not np.isfinite(ewma_decay) or not 0 <= ewma_decay < 1:
        raise ValueError("ewma_decay must be finite and in [0, 1)")
    if not np.isfinite(variance_floor) or variance_floor <= 0:
        raise ValueError("variance_floor must be finite and positive")
    histories = [np.asarray(row, dtype=float) for row in past_daily_variance_history]
    if not histories:
        raise ValueError("past_daily_variance_history must contain at least one origin")
    for row in histories:
        if row.ndim != 1 or row.size == 0 or not np.isfinite(row).all() or (row < 0).any():
            raise ValueError("each past daily variance history must be a nonempty finite nonnegative vector")

    mean = max(float(np.mean(train)), variance_floor)
    median = max(float(np.median(train)), variance_floor)
    persistence, rolling, ewma = [], [], []
    for history in histories:
        persistence.append(max(float(history[-1]) * horizon, variance_floor))
        rolling.append(max(float(np.mean(history[-rolling_window:])) * horizon, variance_floor))
        state = float(history[0])
        for observed in history[1:]:
            state = ewma_decay * state + (1.0 - ewma_decay) * float(observed)
        ewma.append(max(state * horizon, variance_floor))

    count = len(histories)
    return {
        "training_mean_variance": np.full(count, mean, dtype=float),
        "training_median_variance": np.full(count, median, dtype=float),
        "last_daily_variance_persistence": np.asarray(persistence, dtype=float),
        "rolling_daily_variance": np.asarray(rolling, dtype=float),
        "ewma_daily_variance": np.asarray(ewma, dtype=float),
    }


def score_variance_forecasts(
    actual_variance: Sequence[float],
    forecasts: Mapping[str, Sequence[float]],
    *,
    variance_floor: float = DEFAULT_VARIANCE_FLOOR,
) -> dict[str, dict[str, float]]:
    """Score cumulative-variance forecasts with QLIKE, RMSE and MAE.

    QLIKE is ``mean(log(forecast) + actual / forecast)``. The omitted
    ``-log(actual)-1`` terms are common across forecasts for a fixed target
    vector; the forecast is floored to keep the loss finite at zero variance.
    """
    actual = np.asarray(actual_variance, dtype=float)
    if actual.ndim != 1 or actual.size == 0 or not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("actual_variance must be a nonempty finite nonnegative vector")
    if not np.isfinite(variance_floor) or variance_floor <= 0:
        raise ValueError("variance_floor must be finite and positive")
    if not forecasts:
        raise ValueError("forecasts must not be empty")
    result = {}
    for name, raw in forecasts.items():
        prediction = np.asarray(raw, dtype=float)
        if prediction.shape != actual.shape or not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError(f"forecast {name!r} must match actual_variance and be finite and nonnegative")
        safe = np.maximum(prediction, variance_floor)
        error = actual - prediction
        result[str(name)] = {
            "qlike": float(np.mean(np.log(safe) + actual / safe)),
            "rmse": float(np.sqrt(np.mean(np.square(error)))),
            "mae": float(np.mean(np.abs(error))),
        }
    return result
