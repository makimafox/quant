"""Gaussian Nadaraya-Watson regression for finite feature matrices."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


class GaussianNadarayaWatsonRegressor:
    """Kernel-weighted local-constant regression with fit-only scaling.

    Prediction is batched so the query-by-training distance matrix does not
    grow beyond ``batch_size`` rows. Bandwidth is expressed in standardized
    Euclidean distance units.
    """

    def __init__(
        self, bandwidth: float = 1.0, batch_size: int = 256, *, standardize: bool = True
    ) -> None:
        self.bandwidth = bandwidth
        self.batch_size = batch_size
        self.standardize = standardize

    def fit(
        self, features: np.ndarray, target: np.ndarray
    ) -> "GaussianNadarayaWatsonRegressor":
        x = np.asarray(features, dtype=float)
        y = np.asarray(target, dtype=float)
        if x.ndim != 2 or not len(x) or y.ndim != 1 or len(x) != len(y):
            raise ValueError(
                "features and target must be aligned non-empty vectors/matrices"
            )
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("kernel regression inputs must be finite")
        if not np.isfinite(self.bandwidth) or self.bandwidth <= 0:
            raise ValueError("bandwidth must be finite and positive")
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        if not isinstance(self.standardize, bool):
            raise ValueError("standardize must be boolean")
        self.feature_mean_ = (
            x.mean(axis=0) if self.standardize else np.zeros(x.shape[1])
        )
        self.feature_scale_ = x.std(axis=0) if self.standardize else np.ones(x.shape[1])
        self.feature_scale_[self.feature_scale_ == 0] = 1.0
        self.features_ = (x - self.feature_mean_) / self.feature_scale_
        self.target_ = y.copy()
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if not hasattr(self, "features_"):
            raise RuntimeError("fit must be called before predict")
        x = np.asarray(features, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if (
            x.ndim != 2
            or x.shape[1] != self.features_.shape[1]
            or not np.isfinite(x).all()
        ):
            raise ValueError(
                "prediction features must be finite and match the fitted feature count"
            )
        x = (x - self.feature_mean_) / self.feature_scale_
        prediction = np.empty(len(x), dtype=float)
        denominator = 2.0 * float(self.bandwidth) ** 2
        for start in range(0, len(x), self.batch_size):
            stop = min(start + self.batch_size, len(x))
            squared_distance = cdist(
                x[start:stop], self.features_, metric="sqeuclidean"
            )
            # Subtracting the minimum exponent per query preserves ratios and
            # prevents every weight from underflowing for distant queries.
            log_weight = -squared_distance / denominator
            log_weight -= log_weight.max(axis=1, keepdims=True)
            weight = np.exp(log_weight)
            prediction[start:stop] = (weight @ self.target_) / weight.sum(axis=1)
        return prediction
