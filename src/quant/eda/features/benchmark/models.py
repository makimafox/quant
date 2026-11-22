"""Deterministic baseline and linear model adapters for gated research runs.

Adapters are inert until ``fit`` is called. This module never loads data,
constructs targets, or runs experiments by itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from importlib.metadata import PackageNotFoundError, version
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge


TargetType = str


def _features(
    X: Any, expected: tuple[str, ...] | None = None
) -> tuple[np.ndarray, tuple[str, ...]]:
    if isinstance(X, pd.DataFrame):
        if X.empty or X.columns.has_duplicates:
            raise ValueError("X must have rows and unique feature columns")
        if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
            raise ValueError("all model features must be numeric")
        names = tuple(str(c) for c in X.columns)
        array = X.to_numpy(dtype=float)
    else:
        array = np.asarray(X, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("X must be a nonempty two-dimensional matrix")
        names = tuple(f"x{i}" for i in range(array.shape[1]))
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("X must be a nonempty two-dimensional matrix")
    if not np.isfinite(array).all():
        raise ValueError("model inputs must be finite; preprocess missing values first")
    if expected is not None and names != expected:
        raise ValueError("feature schema differs from the fitted model schema")
    return array, names


def _target(y: Any) -> np.ndarray:
    values = np.asarray(y).reshape(-1)
    if values.size == 0:
        raise ValueError("y must contain training targets")
    try:
        valid = np.isfinite(values.astype(float)).all()
    except (TypeError, ValueError):
        valid = not pd.isna(values).any()
    if not valid:
        raise ValueError("y must contain nonmissing finite training targets")
    return values


class ModelAdapter(ABC):
    """Shared fit/predict contract with explicit target compatibility."""

    adapter_id: ClassVar[str]
    target_types: ClassVar[frozenset[str]]

    def __init__(self, *, random_seed: int = 0) -> None:
        if type(random_seed) is not int or random_seed < 0:
            raise ValueError("random_seed must be a nonnegative integer")
        self.random_seed = random_seed
        self._fitted = False
        self._feature_names: tuple[str, ...] | None = None

    def fit(
        self, X_train: Any, y_train: Any, *, target_type: TargetType
    ) -> "ModelAdapter":
        if target_type not in self.target_types:
            raise ValueError(
                f"{self.adapter_id} is incompatible with target_type={target_type!r}"
            )
        X, names = _features(X_train)
        y = _target(y_train)
        if len(X) != len(y):
            raise ValueError("X_train and y_train row counts must match")
        if target_type == "continuous_nonnegative" and np.any(y.astype(float) < 0):
            raise ValueError("continuous_nonnegative targets must be nonnegative")
        self._feature_names = names
        self._fit(X, y)
        self._fitted = True
        self._target_type = target_type
        return self

    @abstractmethod
    def _fit(self, X: np.ndarray, y: np.ndarray) -> None: ...

    @abstractmethod
    def _predict(self, X: np.ndarray) -> np.ndarray: ...

    def predict(self, X: Any) -> np.ndarray:
        if not self._fitted or self._feature_names is None:
            raise RuntimeError("fit must be called before predict")
        values, _ = _features(X, expected=self._feature_names)
        prediction = np.asarray(self._predict(values))
        if (
            prediction.shape[0] != values.shape[0]
            or not np.isfinite(prediction.astype(float)).all()
        ):
            raise RuntimeError("adapter returned invalid predictions")
        return prediction

    def get_config(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "target_types": sorted(self.target_types),
            "random_seed": self.random_seed,
            "fitted": self._fitted,
            "feature_schema": list(self._feature_names or ()),
            "target_type": getattr(self, "_target_type", None),
            **self._parameters(),
        }

    def _parameters(self) -> dict[str, Any]:
        return {}


class TrainingMeanAdapter(ModelAdapter):
    """Training-fold mean baseline; requires only the runner's constant input column."""

    adapter_id = "training_mean"
    target_types = frozenset({"continuous", "continuous_nonnegative"})

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._value = float(np.mean(y.astype(float)))

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self._value)


class PersistenceAdapter(ModelAdapter):
    """Use an explicit lagged-target feature as each origin's persistence value."""

    adapter_id = "persistence"
    target_types = frozenset({"continuous", "continuous_nonnegative"})

    def __init__(
        self, *, lagged_target_column: str = "lagged_target", random_seed: int = 0
    ) -> None:
        super().__init__(random_seed=random_seed)
        if not lagged_target_column:
            raise ValueError("lagged_target_column is required")
        self.lagged_target_column = lagged_target_column

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.lagged_target_column not in self._feature_names:
            raise ValueError(
                "persistence requires its configured lagged-target feature in X_train"
            )
        self._column_index = self._feature_names.index(self.lagged_target_column)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return X[:, self._column_index]

    def _parameters(self) -> dict[str, Any]:
        return {"lagged_target_column": self.lagged_target_column}


class RidgeAdapter(ModelAdapter):
    adapter_id = "ridge"
    target_types = frozenset({"continuous", "continuous_nonnegative"})

    def __init__(self, *, alpha: float = 1.0, random_seed: int = 0) -> None:
        super().__init__(random_seed=random_seed)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = float(alpha)

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        # Match the estimator used by the repository's offline volatility
        # pipelines; fold-local preprocessing remains a separate train-only step.
        self._estimator = Ridge(alpha=self.alpha)
        self._estimator.fit(X, y.astype(float))

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return self._estimator.predict(X)

    def _parameters(self) -> dict[str, Any]:
        return {"alpha": self.alpha}


class LastCloseZeroReturnAdapter(ModelAdapter):
    """Random-walk baseline for forward log-return targets: always predict zero.

    The runner still requires one numeric feature column. Use a constant
    ``intercept_only_constant`` column of ones for this no-engineered-feature
    baseline; it is a schema placeholder, not a predictive feature.
    """

    adapter_id = "last_close_zero_return"
    target_types = frozenset({"continuous"})

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        # There is no fitted state: a random walk implies zero future log return.
        self._value = 0.0

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=float)


class ElasticNetAdapter(ModelAdapter):
    adapter_id = "elastic_net"
    target_types = frozenset({"continuous", "continuous_nonnegative"})

    def __init__(
        self,
        *,
        alpha: float = 0.001,
        l1_ratio: float = 0.5,
        max_iter: int = 10000,
        tol: float = 1e-5,
        random_seed: int = 0,
    ) -> None:
        super().__init__(random_seed=random_seed)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not np.isfinite(l1_ratio) or not 0 <= l1_ratio <= 1:
            raise ValueError("l1_ratio must be in [0, 1]")
        if type(max_iter) is not int or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be finite and positive")
        self.alpha, self.l1_ratio = float(alpha), float(l1_ratio)
        self.max_iter, self.tol = max_iter, float(tol)

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._estimator = ElasticNet(
            alpha=self.alpha,
            l1_ratio=self.l1_ratio,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_seed,
        )
        self._estimator.fit(X, y.astype(float))

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return self._estimator.predict(X)

    def _parameters(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "l1_ratio": self.l1_ratio,
            "max_iter": self.max_iter,
            "tol": self.tol,
        }


class RandomForestAdapter(ModelAdapter):
    adapter_id = "random_forest"
    target_types = frozenset({"continuous", "continuous_nonnegative"})

    def __init__(
        self,
        *,
        n_estimators: int = 300,
        max_depth: int | None = 6,
        min_samples_leaf: int = 10,
        max_features: float | int | str = 0.7,
        n_jobs: int = 1,
        random_seed: int = 0,
    ) -> None:
        super().__init__(random_seed=random_seed)
        if type(n_estimators) is not int or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if max_depth is not None and (type(max_depth) is not int or max_depth < 1):
            raise ValueError("max_depth must be None or a positive integer")
        if type(min_samples_leaf) is not int or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        if type(n_jobs) is not int or n_jobs == 0:
            raise ValueError("n_jobs must be a nonzero integer")
        self.n_estimators, self.max_depth = n_estimators, max_depth
        self.min_samples_leaf, self.max_features = min_samples_leaf, max_features
        self.n_jobs = n_jobs

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._estimator = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            n_jobs=self.n_jobs,
            random_state=self.random_seed,
        )
        self._estimator.fit(X, y.astype(float))

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return self._estimator.predict(X)

    def _parameters(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "n_jobs": self.n_jobs,
        }


class LightGBMAdapter(ModelAdapter):
    """Allow-listed LightGBM regressor; dependency is checked at fit time."""

    adapter_id = "lightgbm"
    target_types = frozenset({"continuous", "continuous_nonnegative"})

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        max_depth: int = 3,
        learning_rate: float = 0.03,
        num_leaves: int = 7,
        min_child_samples: int = 20,
        reg_lambda: float = 10.0,
        n_jobs: int = 1,
        random_seed: int = 0,
    ) -> None:
        super().__init__(random_seed=random_seed)
        if type(n_estimators) is not int or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if type(max_depth) is not int or max_depth < 1:
            raise ValueError("max_depth must be a positive integer")
        if type(num_leaves) is not int or num_leaves < 2:
            raise ValueError("num_leaves must be an integer of at least 2")
        if type(min_child_samples) is not int or min_child_samples < 1:
            raise ValueError("min_child_samples must be a positive integer")
        if type(n_jobs) is not int or n_jobs == 0:
            raise ValueError("n_jobs must be a nonzero integer")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(reg_lambda) or reg_lambda < 0:
            raise ValueError("reg_lambda must be finite and nonnegative")
        self.n_estimators, self.max_depth = n_estimators, max_depth
        self.learning_rate, self.num_leaves = float(learning_rate), num_leaves
        self.min_child_samples, self.reg_lambda = min_child_samples, float(reg_lambda)
        self.n_jobs = n_jobs

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        try:
            installed_version = version("lightgbm")
            from lightgbm import LGBMRegressor
        except (PackageNotFoundError, ImportError) as exc:
            raise RuntimeError(
                "lightgbm adapter requires the already-installed lightgbm package"
            ) from exc
        self._installed_version = installed_version
        self._estimator = LGBMRegressor(
            objective="regression",
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            reg_lambda=self.reg_lambda,
            n_jobs=self.n_jobs,
            random_state=self.random_seed,
            verbosity=-1,
        )
        self._estimator.fit(X, y.astype(float))

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return self._estimator.predict(X)

    def _parameters(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "reg_lambda": self.reg_lambda,
            "n_jobs": self.n_jobs,
            "installed_version": getattr(self, "_installed_version", None),
        }


class LogisticAdapter(ModelAdapter):
    """Deterministic logistic regression for binary/multiclass labels."""

    adapter_id = "logistic_regression"
    target_types = frozenset({"classification"})

    def __init__(
        self,
        *,
        l2: float = 1.0,
        learning_rate: float = 0.1,
        max_iter: int = 1000,
        tolerance: float = 1e-8,
        random_seed: int = 0,
    ) -> None:
        super().__init__(random_seed=random_seed)
        if not np.isfinite(l2) or l2 <= 0:
            raise ValueError("l2 must be finite and positive")
        if type(max_iter) is not int or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        self.l2 = float(l2)
        self.max_iter, self.tolerance = max_iter, float(tolerance)

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(np.unique(y)) < 2:
            raise ValueError(
                "logistic_regression requires at least two training classes"
            )
        self._estimator = LogisticRegression(
            C=1.0 / self.l2,
            solver="lbfgs",
            max_iter=self.max_iter,
            tol=self.tolerance,
            random_state=self.random_seed,
        )
        self._estimator.fit(X, y)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return self._estimator.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        if not self._fitted or self._feature_names is None:
            raise RuntimeError("fit must be called before predict_proba")
        values, _ = _features(X, expected=self._feature_names)
        return self._estimator.predict_proba(values)

    def get_classes(self) -> list[Any]:
        """Return probability-column labels in the fitted estimator's order."""
        if not self._fitted:
            raise RuntimeError("fit must be called before get_classes")
        return [
            value.item() if isinstance(value, np.generic) else value
            for value in self._estimator.classes_
        ]

    def _parameters(self) -> dict[str, Any]:
        return {
            "l2": self.l2,
            "max_iter": self.max_iter,
            "tolerance": self.tolerance,
            "solver": "lbfgs",
            "class_labels": self.get_classes() if self._fitted else None,
        }


class EWMAVolatilityAdapter(ModelAdapter):
    adapter_id = "ewma_volatility"
    target_types = frozenset({"continuous_nonnegative"})

    def __init__(self, *, alpha: float = 0.06, random_seed: int = 0) -> None:
        super().__init__(random_seed=random_seed)
        if not np.isfinite(alpha) or not (0 < alpha <= 1):
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = float(alpha)

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        values = y.astype(float)
        if np.any(values < 0):
            raise ValueError("EWMA volatility target values must be nonnegative")
        level = values[0]
        for value in values[1:]:
            level = self.alpha * value + (1 - self.alpha) * level
        self._value = float(level)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self._value)

    def _parameters(self) -> dict[str, Any]:
        return {"alpha": self.alpha}


def build_model_adapter(adapter_id: str, **config: Any) -> ModelAdapter:
    """Construct one allow-listed model adapter by registry ID."""
    adapters = {
        "last_close_zero_return": LastCloseZeroReturnAdapter,
        "training_mean": TrainingMeanAdapter,
        "persistence": PersistenceAdapter,
        "ridge": RidgeAdapter,
        "elastic_net": ElasticNetAdapter,
        "random_forest": RandomForestAdapter,
        "lightgbm": LightGBMAdapter,
        "logistic_regression": LogisticAdapter,
        "ewma_volatility": EWMAVolatilityAdapter,
    }
    try:
        return adapters[adapter_id](**config)
    except KeyError as exc:
        raise ValueError(f"unsupported model adapter: {adapter_id}") from exc
