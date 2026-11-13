"""Fixed one-feature Ridge model for log realized variance.

The fit has training-only sample standardization (ddof=1), an unpenalized
intercept, and objective SSE + 1.0 * slope**2. No empirical data access occurs.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np

from quant.models.offline_volatility_training import qlike


ALPHA = 1.0
VARIANCE_FLOOR = 1e-12


@dataclass(frozen=True)
class CojumpVarianceRidge:
    feature_mean: float
    feature_sd: float
    intercept: float
    slope: float

    @classmethod
    def fit(cls, feature: Sequence[float], realized_variance: Sequence[float]) -> "CojumpVarianceRidge":
        x, y = np.asarray(feature, dtype=float), np.asarray(realized_variance, dtype=float)
        if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2:
            raise ValueError("training feature and variance must be aligned vectors with at least two rows")
        if not np.isfinite(x).all() or not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("training features and variances must be finite; variances must be nonnegative")
        mean, sd = float(np.mean(x)), float(np.std(x, ddof=1))
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError("training feature sample standard deviation must be positive")
        z = (x - mean) / sd
        log_y = np.log(np.maximum(y, VARIANCE_FLOOR))
        z_mean, y_mean = float(np.mean(z)), float(np.mean(log_y))
        centered = z - z_mean
        denom = float(centered @ centered) + ALPHA
        slope = float(centered @ (log_y - y_mean) / denom)
        intercept = y_mean - slope * z_mean
        params = np.array([mean, sd, intercept, slope])
        if not np.isfinite(params).all():
            raise ValueError("fitted Ridge parameters are nonfinite")
        return cls(mean, sd, intercept, slope)

    def predict(self, feature: Sequence[float]) -> np.ndarray:
        x = np.asarray(feature, dtype=float)
        if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
            raise ValueError("forecast feature must be a nonempty finite vector")
        prediction = np.exp(self.intercept + self.slope * ((x - self.feature_mean) / self.feature_sd))
        if not np.isfinite(prediction).all() or (prediction <= 0).any():
            raise ValueError("variance forecast is nonfinite or nonpositive")
        return prediction


def score_qlike(actual_variance: Sequence[float], forecast: Sequence[float]) -> np.ndarray:
    """Delegate to the repository's common row-wise QLIKE implementation."""
    return qlike(np.asarray(actual_variance, float), np.asarray(forecast, float))
