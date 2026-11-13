"""Pure target and price-reconstruction helpers for Phase 82 software checks.

Calling these helpers on empirical warehouse observations is prohibited until
operation-specific target-construction eligibility passes. This module does
not access the warehouse or grant authorization.
"""
from __future__ import annotations

import numpy as np

HORIZONS = (1, 5, 20)


def forward_log_return_targets(
    closes: np.ndarray, horizon: int, *, data_classification: str = "SYNTHETIC_SOFTWARE_TEST_ONLY"
) -> tuple[np.ndarray, np.ndarray]:
    """Return target values and origin indices using closes at t and t+h.

    Only synthetic fixtures may be passed during current software verification.
    The caller is responsible for enforcing eligibility before using empirical
    inputs and for retaining the source's verified native row ordering.
    """
    if data_classification != "SYNTHETIC_SOFTWARE_TEST_ONLY":
        raise PermissionError("Phase 82 target construction is restricted to synthetic software fixtures while empirical eligibility is blocked")
    values = np.asarray(closes, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("closes must be a one-dimensional series with at least two rows")
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}")
    if len(values) <= horizon:
        raise ValueError(f"at least horizon + 1 closes are required (need {horizon + 1})")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("closes must be finite and strictly positive")
    origins = np.arange(0, len(values) - horizon)
    targets = np.log(values[origins + horizon] / values[origins])
    return targets, origins


def reconstruct_price(origin_close: np.ndarray, predicted_log_return: np.ndarray) -> np.ndarray:
    """Reconstruct future prices from origin closes and predicted log returns."""
    close = np.asarray(origin_close, dtype=float)
    pred = np.asarray(predicted_log_return, dtype=float)
    if close.shape != pred.shape:
        raise ValueError("origin_close and predicted_log_return must have identical shapes")
    if not np.isfinite(close).all() or (close <= 0).any() or not np.isfinite(pred).all():
        raise ValueError("closes must be positive finite and predictions finite")
    result = close * np.exp(pred)
    if not np.isfinite(result).all():
        raise ValueError("price reconstruction overflowed")
    return result
