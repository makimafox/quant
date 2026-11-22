"""Target-aware evaluation metrics for benchmark predictions."""

from __future__ import annotations

from typing import Sequence

import numpy as np


METRICS_BY_TARGET = {
    "continuous": frozenset({"mae", "rmse"}),
    "continuous_nonnegative": frozenset({"mae", "rmse", "qlike"}),
    "classification": frozenset(
        {"accuracy", "balanced_accuracy", "log_loss", "brier_score"}
    ),
}


def validate_metrics(
    target_type: str, requested: Sequence[str], *, supports_probabilities: bool
) -> None:
    """Reject metrics outside target semantics or adapter capability."""
    if target_type not in METRICS_BY_TARGET:
        raise ValueError(f"unsupported target type: {target_type}")
    unsupported = set(requested) - METRICS_BY_TARGET[target_type]
    if unsupported:
        raise ValueError(
            f"metrics incompatible with target type {target_type}: {sorted(unsupported)}"
        )
    if set(requested) & {"log_loss", "brier_score"} and not supports_probabilities:
        raise ValueError(
            "requested classification probability metrics require predict_proba"
        )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_type: str,
    *,
    probabilities: np.ndarray | None = None,
    classes: np.ndarray | None = None,
    requested: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute deterministic target-compatible metrics.

    For continuous nonnegative volatility levels, QLIKE is calculated on the
    implied variance (squared volatility) forecasts and realizations.
    """
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("predictions must align with a nonempty evaluation target")
    if target_type in {"continuous", "continuous_nonnegative"}:
        true = np.asarray(y_true, dtype=float)
        pred = np.asarray(y_pred, dtype=float)
        if not np.isfinite(true).all() or not np.isfinite(pred).all():
            raise ValueError("continuous targets and predictions must be finite")
        if target_type == "continuous_nonnegative" and (true < 0).any():
            raise ValueError("continuous_nonnegative targets cannot be negative")
        error = pred - true
        scores = {
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error**2))),
        }
        if target_type == "continuous_nonnegative":
            if (pred <= 0).any():
                raise ValueError(
                    "volatility QLIKE requires strictly positive forecasts"
                )
            forecast_variance, realized_variance = pred**2, true**2
            scores["qlike"] = float(
                np.mean(
                    np.log(forecast_variance) + realized_variance / forecast_variance
                )
            )
    elif target_type == "classification":
        true, pred = np.asarray(y_true), np.asarray(y_pred)
        scores = {"accuracy": float(np.mean(true == pred))}
        labels = np.unique(true)
        recalls = [float(np.mean(pred[true == label] == label)) for label in labels]
        scores["balanced_accuracy"] = float(np.mean(recalls))
        if probabilities is not None and classes is not None:
            probabilities = np.asarray(probabilities, dtype=float)
            classes = np.asarray(classes)
            if probabilities.shape != (len(true), len(classes)):
                raise ValueError(
                    "class probabilities must align with targets and model classes"
                )
            if not np.isfinite(probabilities).all() or (probabilities < 0).any():
                raise ValueError("class probabilities must be finite and nonnegative")
            class_lookup = {
                value: index for index, value in enumerate(classes.tolist())
            }
            try:
                true_columns = np.array(
                    [class_lookup[value] for value in true], dtype=int
                )
            except KeyError as exc:
                raise ValueError(
                    "evaluation target includes a class absent from training"
                ) from exc
            chosen = probabilities[np.arange(len(true)), true_columns]
            if (chosen <= 0).any():
                raise ValueError(
                    "class probabilities for observed labels must be positive for log_loss"
                )
            scores["log_loss"] = float(-np.mean(np.log(chosen)))
            one_hot = np.eye(len(classes))[true_columns]
            scores["brier_score"] = float(
                np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
            )
    else:
        raise ValueError(f"unsupported target type: {target_type}")
    return (
        scores
        if requested is None
        else {key: value for key, value in scores.items() if key in requested}
    )


def reconstruct_price_levels(
    origin_close: np.ndarray, forward_log_return: np.ndarray
) -> np.ndarray:
    """Reconstruct quoted price levels as origin close times exp(log return)."""
    origin = np.asarray(origin_close, dtype=float).reshape(-1)
    returns = np.asarray(forward_log_return, dtype=float).reshape(-1)
    if not len(origin) or len(origin) != len(returns):
        raise ValueError("origin closes and log returns must be nonempty and aligned")
    if not np.isfinite(origin).all() or (origin <= 0).any():
        raise ValueError("origin closes must be finite and strictly positive")
    if not np.isfinite(returns).all():
        raise ValueError("forward log returns must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        prices = origin * np.exp(returns)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("reconstructed prices must be finite and strictly positive")
    return prices


def compute_price_metrics(
    origin_close: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    requested: Sequence[str] | None = None,
) -> dict[str, float]:
    """Score quoted prices reconstructed from forward log-return targets.

    ``y_true`` and ``y_pred`` are log returns, with the Phase83 contract
    ``ln(C[t+h] / C[t])``. Origin closes are carried separately from model
    features and are never passed to an adapter by this helper.
    """
    truth = np.asarray(y_true, dtype=float).reshape(-1)
    prediction = np.asarray(y_pred, dtype=float).reshape(-1)
    if (
        not len(truth)
        or len(truth) != len(prediction)
        or len(truth) != len(np.asarray(origin_close).reshape(-1))
    ):
        raise ValueError(
            "origin closes and log-return targets/predictions must be nonempty and aligned"
        )
    actual_price = reconstruct_price_levels(origin_close, truth)
    predicted_price = reconstruct_price_levels(origin_close, prediction)
    error = predicted_price - actual_price
    scores = {
        "price_mae": float(np.mean(np.abs(error))),
        "price_rmse": float(np.sqrt(np.mean(error**2))),
    }
    if requested is None:
        return scores
    unsupported = set(requested) - set(scores)
    if unsupported:
        raise ValueError(f"unsupported quoted-price metrics: {sorted(unsupported)}")
    return {key: scores[key] for key in requested}


def compute_return_diagnostics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Return direction accuracy and signed forecast bias for aligned returns.

    Direction is the sign of the forward return; zero is treated as its own
    direction. Bias is mean(prediction - realization), in log-return units.
    This helper does not score prices or choose a baseline.
    """
    truth = np.asarray(y_true, dtype=float).reshape(-1)
    prediction = np.asarray(y_pred, dtype=float).reshape(-1)
    if not len(truth) or len(truth) != len(prediction):
        raise ValueError("return targets and predictions must be nonempty and aligned")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("return targets and predictions must be finite")
    return {
        "directional_accuracy": float(np.mean(np.sign(prediction) == np.sign(truth))),
        "forecast_bias": float(np.mean(prediction - truth)),
    }


def compute_baseline_relative_improvement(
    baseline_error: float, candidate_error: float
) -> float:
    """Return fractional reduction in a nonnegative error metric versus baseline.

    Positive values favor the candidate, zero is a tie, and negative values
    mean the candidate error is larger. A zero-error baseline has no defined
    relative denominator and is rejected rather than silently clipped.
    """
    baseline = float(baseline_error)
    candidate = float(candidate_error)
    if not np.isfinite(baseline) or not np.isfinite(candidate):
        raise ValueError("baseline and candidate errors must be finite")
    if baseline <= 0 or candidate < 0:
        raise ValueError(
            "baseline error must be positive and candidate error nonnegative"
        )
    return float((baseline - candidate) / baseline)
