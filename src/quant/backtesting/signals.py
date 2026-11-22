"""Transparent return forecasts to position signals and validation tuning."""

from __future__ import annotations

import numpy as np


def forecast_to_signal(
    predicted_log_return: np.ndarray,
    *,
    threshold: float = 0.0,
    mode: str = "long_short",
    position_size: float = 1.0,
    max_leverage: float = 1.0,
) -> np.ndarray:
    """Map predicted log returns into bounded signed exposure."""
    forecast = np.asarray(predicted_log_return, dtype=float)
    if (
        forecast.ndim != 1
        or not np.isfinite(forecast).all()
        or not np.isfinite(threshold)
        or threshold < 0
        or mode not in {"long_short", "long_only", "short_only"}
        or not np.isfinite(position_size)
        or position_size < 0
        or not np.isfinite(max_leverage)
        or max_leverage < 0
    ):
        raise ValueError("invalid forecast, threshold, mode, size, or leverage")
    arithmetic_return = np.expm1(forecast)
    signal = np.zeros(len(forecast), dtype=float)
    signal[arithmetic_return > threshold] = 1.0
    signal[arithmetic_return < -threshold] = -1.0
    if mode == "long_only":
        signal[signal < 0] = 0.0
    elif mode == "short_only":
        signal[signal > 0] = 0.0
    return signal * min(position_size, max_leverage)


def tune_return_threshold(
    predicted_log_return: np.ndarray,
    realized_log_return: np.ndarray,
    *,
    candidates: tuple[float, ...] | None = None,
) -> float:
    """Choose a threshold by mean signed return on a past-only tuning block."""
    predicted = np.asarray(predicted_log_return, dtype=float)
    realized = np.asarray(realized_log_return, dtype=float)
    if (
        predicted.ndim != 1
        or predicted.shape != realized.shape
        or len(predicted) == 0
        or not np.isfinite(predicted).all()
        or not np.isfinite(realized).all()
    ):
        raise ValueError("threshold tuning needs aligned, non-empty finite vectors")
    if candidates is None:
        absolute = np.abs(np.expm1(predicted))
        candidates = tuple(
            sorted(
                {
                    0.0,
                    *(float(np.quantile(absolute, q)) for q in (0.25, 0.5, 0.75, 0.9)),
                }
            )
        )
    if not candidates or any(not np.isfinite(x) or x < 0 for x in candidates):
        raise ValueError("threshold candidates must be finite and non-negative")
    best_threshold, best_score = 0.0, -np.inf
    for threshold in candidates:
        signal = np.sign(np.expm1(predicted)) * (
            np.abs(np.expm1(predicted)) > threshold
        )
        score = float(np.mean(signal * np.expm1(realized)))
        if score > best_score:
            best_threshold, best_score = float(threshold), score
    return best_threshold
