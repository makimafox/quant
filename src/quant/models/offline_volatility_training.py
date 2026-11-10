"""Fold-local training primitives for the bounded Phase 19 variance study.

This module deliberately contains no data loader. Callers must enforce source
eligibility before obtaining empirical observations.
"""
from __future__ import annotations

from itertools import product
from typing import Sequence

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
ELASTIC_L1_RATIOS = (0.2, 0.5, 0.8)
VARIANCE_FLOOR = 1e-12


def qlike(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """Return row QLIKE losses for positive variance forecasts."""
    y, f = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    if y.ndim != 1 or y.size == 0 or f.shape != y.shape:
        raise ValueError("actual and forecast must be nonempty equal-length vectors")
    if not np.isfinite(y).all() or (y < 0).any() or not np.isfinite(f).all() or (f <= 0).any():
        raise ValueError("actuals must be finite/nonnegative and forecasts finite/positive")
    safe = np.maximum(f, VARIANCE_FLOOR)
    return np.log(safe) + y / safe


def candidate_grid() -> tuple[tuple[str, float, float | None], ...]:
    """The predeclared five Ridge and fifteen ElasticNet configurations."""
    return tuple([("ridge", a, None) for a in ALPHAS] +
                 [("elasticnet", a, ratio) for a, ratio in product(ALPHAS, ELASTIC_L1_RATIOS)])


def _pipeline(family: str, alpha: float, l1_ratio: float | None):
    if family == "ridge":
        estimator = Ridge(alpha=alpha)
    elif family == "elasticnet" and l1_ratio is not None:
        estimator = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=100_000, tol=1e-8)
    else:
        raise ValueError("unsupported model configuration")
    # Both transforms are fit solely by Pipeline.fit on the current train fold.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def select_and_fit_outer_fold(
    features: np.ndarray,
    target: np.ndarray,
    inner_folds: Sequence[tuple[Sequence[int], Sequence[int]]],
    outer_train_indices: Sequence[int],
    outer_eval_indices: Sequence[int],
    family: str | None = None,
) -> dict[str, object]:
    """Tune log-variance regressors by pooled inner QLIKE, then fit outer fold.

    Fold indices are relative to the supplied aligned feature/target arrays.
    The caller owns chronological construction and interval purging.
    """
    x, y = np.asarray(features, float), np.asarray(target, float)
    if (x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(y).all() or
            (y < 0).any() or np.isinf(x).any()):
        raise ValueError("features must be a matrix aligned to finite nonnegative variance targets")
    train, evaluate = np.asarray(outer_train_indices, int), np.asarray(outer_eval_indices, int)
    if (not len(train) or not len(evaluate) or np.intersect1d(train, evaluate).size or
            np.any(train < 0) or np.any(evaluate < 0) or
            np.any(train >= len(y)) or np.any(evaluate >= len(y))):
        raise ValueError("outer train/evaluation indices must be nonempty and disjoint")
    if family not in (None, "ridge", "elasticnet"):
        raise ValueError("family must be ridge, elasticnet, or None")
    if any(not set(np.asarray(idx, int)).issubset(set(train))
           for pair in inner_folds for idx in pair):
        raise ValueError("inner folds must be subsets of the outer training rows")
    trials = []
    configurations = [c for c in candidate_grid() if family is None or c[0] == family]
    for model_family, alpha, ratio in configurations:
        losses = []
        failure = None
        for inner_train, inner_eval in inner_folds:
            it, iv = np.asarray(inner_train, int), np.asarray(inner_eval, int)
            if (not len(it) or not len(iv) or np.intersect1d(it, iv).size or
                    np.any(it < 0) or np.any(iv < 0) or np.any(it >= len(y)) or np.any(iv >= len(y))):
                raise ValueError("inner train/evaluation indices must be nonempty and disjoint")
            try:
                model = _pipeline(model_family, alpha, ratio)
                model.fit(x[it], np.log(np.maximum(y[it], VARIANCE_FLOOR)))
                pred = np.exp(np.clip(model.predict(x[iv]), np.log(VARIANCE_FLOOR), 10.0))
                losses.extend(qlike(y[iv], pred).tolist())
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                failure = f"{type(exc).__name__}: {exc}"
                break
        trials.append({"family": model_family, "alpha": alpha, "l1_ratio": ratio,
                       "mean_qlike": float(np.mean(losses)) if losses and failure is None else None,
                       "status": "OK" if losses and failure is None else "FAILED",
                       "failure": failure})
    successful = [trial for trial in trials if trial["status"] == "OK"]
    if not successful:
        raise ValueError("all registered configurations failed in inner-fold fitting")
    # Deterministic tie rule: lower alpha, then lower l1_ratio.
    chosen = min(successful, key=lambda r: (r["mean_qlike"], r["alpha"], r["l1_ratio"] or 0.0))
    fitted = _pipeline(str(chosen["family"]), float(chosen["alpha"]), chosen["l1_ratio"])
    fitted.fit(x[train], np.log(np.maximum(y[train], VARIANCE_FLOOR)))
    predictions = np.exp(np.clip(fitted.predict(x[evaluate]), np.log(VARIANCE_FLOOR), 10.0))
    return {"selected": chosen, "inner_trials": trials, "predictions": predictions,
            "evaluation_indices": evaluate.copy(), "model": fitted}
