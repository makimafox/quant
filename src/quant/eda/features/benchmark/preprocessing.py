"""Train-only numeric imputation and scaling for benchmark folds."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def _matrix(X: Any) -> tuple[np.ndarray, tuple[str, ...]]:
    if isinstance(X, pd.DataFrame):
        if X.empty or X.columns.has_duplicates:
            raise ValueError("X must have rows and unique feature columns")
        if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
            raise ValueError("all preprocessing features must be numeric")
        names = tuple(str(c) for c in X.columns)
        values = X.to_numpy(dtype=float)
    else:
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
            raise ValueError("X must be a nonempty two-dimensional matrix")
        names = tuple(f"x{i}" for i in range(values.shape[1]))
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("X must be a nonempty two-dimensional matrix")
    if np.isinf(values).any():
        raise ValueError("infinite feature values are invalid")
    return values, names


class TrainOnlyPreprocessor:
    """Median imputation and optional standardization fitted only on train rows.

    Call ``fit_transform`` with the training fold first, then ``transform`` on
    validation/test folds. The original feature order is enforced at every call.
    """

    def __init__(self, *, scale: bool = True) -> None:
        if not isinstance(scale, bool):
            raise ValueError("scale must be a boolean")
        self.scale = bool(scale)
        self._fitted = False
        self._imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self._scaler = StandardScaler() if self.scale else None

    def fit_transform(self, X_train: Any) -> np.ndarray:
        if self._fitted:
            raise RuntimeError(
                "preprocessor is already fitted; create a new instance per training fold"
            )
        values, names = _matrix(X_train)
        if np.isnan(values).all(axis=0).any():
            raise ValueError(
                "cannot impute a feature that is entirely missing in training data"
            )
        imputed = self._imputer.fit_transform(values)
        transformed = self._scaler.fit_transform(imputed) if self._scaler else imputed
        self._feature_names = names
        self._fitted = True
        return np.asarray(transformed, dtype=float)

    def transform(self, X: Any) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(
                "fit_transform must be called on training rows before transform"
            )
        values, names = _matrix(X)
        if names != self._feature_names:
            raise ValueError(
                "feature schema differs from the fitted preprocessor schema"
            )
        imputed = self._imputer.transform(values)
        transformed = self._scaler.transform(imputed) if self._scaler else imputed
        return np.asarray(transformed, dtype=float)

    def get_config(self) -> dict[str, Any]:
        return {
            "imputation": "median",
            "scaling": "standard" if self.scale else "none",
            "fit_scope": "training_rows_only",
            "fitted": self._fitted,
            "feature_schema": list(getattr(self, "_feature_names", ())),
            "training_imputation_values": self._imputer.statistics_.tolist()
            if self._fitted
            else None,
            "training_means": self._scaler.mean_.tolist()
            if self._fitted and self._scaler
            else None,
            "training_scales": self._scaler.scale_.tolist()
            if self._fitted and self._scaler
            else None,
        }
