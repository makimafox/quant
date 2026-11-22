"""Pure target construction and scoring helpers for Gold forecasting research.

No data is loaded here. Callers must supply canonical-order prices and must fit
calibrators/regime thresholds on inner-training evidence only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score


def assert_purged_temporal_partition(
    train_indices: Iterable[int],
    validation_indices: Iterable[int],
    *,
    horizon: int,
    boundary: int = 2064,
) -> None:
    """Validate chronological order, horizon purge, and strict target cutoff."""
    raw_train = np.asarray(list(train_indices))
    raw_validation = np.asarray(list(validation_indices))
    if raw_train.dtype.kind not in "iu" or raw_validation.dtype.kind not in "iu":
        raise ValueError("timeline indices must be integers")
    train = raw_train.astype(int, copy=False)
    validation = raw_validation.astype(int, copy=False)
    if train.ndim != 1 or validation.ndim != 1 or not len(train) or not len(validation):
        raise ValueError("training and validation indices must be nonempty vectors")
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, (int, np.integer))
        or isinstance(boundary, bool)
        or not isinstance(boundary, (int, np.integer))
        or horizon < 1
        or boundary < 1
        or (train < 0).any()
        or (validation < 0).any()
        or len(np.unique(train)) != len(train)
        or len(np.unique(validation)) != len(validation)
    ):
        raise ValueError(
            "invalid horizon, boundary, or duplicate/negative timeline indices"
        )
    if np.intersect1d(train, validation).size:
        raise ValueError("training and validation origins must be disjoint")
    if train.max() >= validation.min():
        raise ValueError("training origins must precede every validation origin")
    if np.any(train + horizon >= validation.min()):
        raise ValueError(
            "training targets overlap the validation period; purge horizon rows"
        )
    if np.any(train + horizon >= boundary) or np.any(validation + horizon >= boundary):
        raise ValueError("a target crosses the strict development boundary")


def purged_inner_walk_forward_folds(
    outer_training_indices: Iterable[int],
    *,
    horizon: int,
    boundary: int = 2064,
    minimum_outer_rows: int = 300,
    minimum_fit_rows: int = 100,
    minimum_validation_rows: int = 30,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Create the project's two expanding, horizon-purged inner folds.

    The frozen cut fractions are 58% and 78% of the outer-training timeline.
    Each later inner fit may use earlier inner-validation rows, while its own
    target windows are purged before validation. Row indices remain canonical.
    """
    raw = np.asarray(list(outer_training_indices))
    if raw.ndim != 1 or raw.dtype.kind not in "iu":
        raise ValueError("outer training indices must be an integer vector")
    rows = raw.astype(int, copy=False)
    if (
        not len(rows)
        or (rows < 0).any()
        or np.any(np.diff(rows) <= 0)
        or minimum_outer_rows < 1
        or minimum_fit_rows < 1
        or minimum_validation_rows < 1
        or isinstance(horizon, bool)
        or not isinstance(horizon, (int, np.integer))
        or horizon < 1
        or isinstance(boundary, bool)
        or not isinstance(boundary, (int, np.integer))
        or boundary < 1
    ):
        raise ValueError(
            "outer rows must be strictly increasing and fold minimums positive"
        )
    if len(rows) < minimum_outer_rows:
        return []
    if np.any(rows + horizon >= boundary):
        raise ValueError("outer training targets cross the strict development boundary")

    start, end = int(rows[0]), int(rows[-1]) + 1
    span = end - start
    cuts = (start + int(span * 0.58), start + int(span * 0.78))
    ends = (cuts[1], end)
    folds = []
    for number, (valid_start, valid_end) in enumerate(zip(cuts, ends), start=1):
        fit = rows[rows + horizon < valid_start]
        validation = rows[(rows >= valid_start) & (rows < valid_end)]
        if len(fit) < minimum_fit_rows or len(validation) < minimum_validation_rows:
            continue
        assert_purged_temporal_partition(
            fit, validation, horizon=horizon, boundary=boundary
        )
        folds.append((f"inner_{number}", fit.copy(), validation.copy()))
    return folds


def construct_gold_targets(
    close: Iterable[float],
    horizons: tuple[int, ...] = (1, 5, 20),
    *,
    volatility_window: int = 20,
    min_volatility_observations: int | None = None,
    epsilon: float = 1e-8,
) -> pd.DataFrame:
    """Construct raw, ex-ante volatility-normalized, direction, and future RV.

    Volatility scale is the rolling sample standard deviation of one-row log
    returns, shifted one row so it only uses observations strictly before the
    origin, then multiplied by ``sqrt(horizon)``. Future realized volatility is
    ``sqrt(sum(r[t+1:t+h+1] ** 2))``. Original row positions are preserved.
    """
    prices = np.asarray(list(close), dtype=float)
    if (
        prices.ndim != 1
        or len(prices) < 2
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):
        raise ValueError(
            "close must be a finite one-dimensional vector of positive prices"
        )
    if (
        not horizons
        or any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in horizons)
        or len(set(horizons)) != len(horizons)
    ):
        raise ValueError("horizons must be unique positive integers")
    if (
        isinstance(volatility_window, bool)
        or not isinstance(volatility_window, int)
        or volatility_window < 2
    ):
        raise ValueError("volatility_window must be an integer >= 2")
    min_obs = (
        min(volatility_window, max(5, volatility_window // 2))
        if min_volatility_observations is None
        else min_volatility_observations
    )
    if (
        isinstance(min_obs, bool)
        or not isinstance(min_obs, int)
        or not 2 <= min_obs <= volatility_window
    ):
        raise ValueError(
            "min_volatility_observations must be between 2 and volatility_window"
        )
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    daily = np.full(len(prices), np.nan, dtype=float)
    daily[1:] = np.diff(np.log(prices))
    ex_ante_daily_vol = (
        pd.Series(daily)
        .rolling(
            volatility_window,
            min_periods=min_obs,
        )
        .std(ddof=1)
        .shift(1)
        .to_numpy(float)
    )
    result: dict[str, Any] = {
        "original_timeline_index": np.arange(len(prices), dtype=int)
    }
    squared = np.nan_to_num(daily, nan=0.0) ** 2
    for horizon in horizons:
        raw = np.full(len(prices), np.nan, dtype=float)
        raw[:-horizon] = np.log(prices[horizon:] / prices[:-horizon])
        scale = ex_ante_daily_vol * np.sqrt(horizon)
        valid_scale = np.isfinite(scale)
        scale[valid_scale] = np.maximum(scale[valid_scale], epsilon)
        normalized = np.full(len(prices), np.nan, dtype=float)
        normalized[valid_scale] = raw[valid_scale] / scale[valid_scale]
        direction = np.full(len(prices), np.nan, dtype=float)
        valid_target = np.isfinite(raw)
        direction[valid_target] = (raw[valid_target] > 0).astype(float)
        future_rv = np.full(len(prices), np.nan, dtype=float)
        if horizon < len(prices):
            rolling_sq = np.convolve(
                squared[1:], np.ones(horizon, dtype=float), mode="valid"
            )
            future_rv[: len(rolling_sq)] = np.sqrt(rolling_sq)
        result[f"raw_log_return_h{horizon}"] = raw
        result[f"ex_ante_volatility_scale_h{horizon}"] = scale
        result[f"volatility_normalized_return_h{horizon}"] = normalized
        result[f"direction_h{horizon}"] = direction
        result[f"future_realized_volatility_h{horizon}"] = future_rv
    return pd.DataFrame(result)


def construct_gold_targets_sparse(
    close_by_canonical_index: Iterable[float],
    horizons: tuple[int, ...] = (1, 5, 20),
    *,
    volatility_window: int = 20,
    min_volatility_observations: int | None = None,
    epsilon: float = 1e-8,
) -> pd.DataFrame:
    """Construct targets on a canonical timeline that may contain missing prices.

    Each finite ``close_by_canonical_index[i]`` is the close at Gold observation
    index ``i``. A target is emitted only when every required close-to-close
    return is observed. Missing rows are never compressed out of the timeline.
    The ex-ante scale uses only returns ending before the target origin.
    """
    prices = np.asarray(list(close_by_canonical_index), dtype=float)
    if (
        prices.ndim != 1
        or len(prices) < 2
        or np.isinf(prices).any()
        or (prices[np.isfinite(prices)] <= 0).any()
        or np.isfinite(prices).sum() < 2
    ):
        raise ValueError(
            "canonical close vector must contain at least two positive finite prices"
        )
    if (
        not horizons
        or any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in horizons)
        or len(set(horizons)) != len(horizons)
    ):
        raise ValueError("horizons must be unique positive integers")
    if (
        isinstance(volatility_window, bool)
        or not isinstance(volatility_window, int)
        or volatility_window < 2
    ):
        raise ValueError("volatility_window must be an integer >= 2")
    min_obs = (
        min(volatility_window, max(5, volatility_window // 2))
        if min_volatility_observations is None
        else min_volatility_observations
    )
    if (
        isinstance(min_obs, bool)
        or not isinstance(min_obs, int)
        or not 2 <= min_obs <= volatility_window
    ):
        raise ValueError(
            "min_volatility_observations must be between 2 and volatility_window"
        )
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    daily = np.full(len(prices), np.nan, dtype=float)
    adjacent = np.isfinite(prices[1:]) & np.isfinite(prices[:-1])
    daily[1:][adjacent] = np.log(prices[1:][adjacent] / prices[:-1][adjacent])
    result: dict[str, Any] = {
        "canonical_timeline_index": np.arange(len(prices), dtype=int)
    }
    for horizon in horizons:
        raw = np.full(len(prices), np.nan, dtype=float)
        scale = np.full(len(prices), np.nan, dtype=float)
        direction = np.full(len(prices), np.nan, dtype=float)
        future_rv = np.full(len(prices), np.nan, dtype=float)
        normalized = np.full(len(prices), np.nan, dtype=float)
        for origin in range(len(prices)):
            future = daily[origin + 1 : origin + horizon + 1]
            if len(future) == horizon and np.isfinite(future).all():
                raw[origin] = float(future.sum())
                future_rv[origin] = float(np.sqrt(np.square(future).sum()))
                direction[origin] = float(raw[origin] > 0)
            past = daily[max(0, origin - volatility_window) : origin]
            past = past[np.isfinite(past)]
            if len(past) >= min_obs:
                scale[origin] = max(
                    float(np.std(past, ddof=1)) * np.sqrt(horizon), epsilon
                )
                if np.isfinite(raw[origin]):
                    normalized[origin] = raw[origin] / scale[origin]
        result[f"raw_log_return_h{horizon}"] = raw
        result[f"ex_ante_volatility_scale_h{horizon}"] = scale
        result[f"volatility_normalized_return_h{horizon}"] = normalized
        result[f"direction_h{horizon}"] = direction
        result[f"future_realized_volatility_h{horizon}"] = future_rv
    return pd.DataFrame(result)


def volatility_baseline_forecasts(
    close: Iterable[float],
    horizon: int,
    *,
    rolling_window: int = 20,
    ewma_decay: float = 0.94,
) -> pd.DataFrame:
    """Build persistence, rolling-volatility, and EWMA forecasts of future RV.

    At origin ``t``, every baseline uses returns no later than ``t - 1``;
    realized volatility is ``sqrt(sum(r[t+1:t+h+1] ** 2))``. The persistence
    forecast repeats the realized volatility over the latest available
    horizon-sized window. Rolling and EWMA forecasts scale daily volatility by
    ``sqrt(h)``.
    """
    prices = np.asarray(list(close), dtype=float)
    if (
        prices.ndim != 1
        or len(prices) < 2
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):
        raise ValueError(
            "close must be a finite one-dimensional vector of positive prices"
        )
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if (
        isinstance(rolling_window, bool)
        or not isinstance(rolling_window, int)
        or rolling_window < 2
    ):
        raise ValueError("rolling_window must be an integer >= 2")
    if not np.isfinite(ewma_decay) or not 0 < ewma_decay < 1:
        raise ValueError("ewma_decay must lie strictly between 0 and 1")

    daily = np.full(len(prices), np.nan, dtype=float)
    daily[1:] = np.diff(np.log(prices))
    future_rv = np.full(len(prices), np.nan, dtype=float)
    if horizon < len(prices):
        future_rv[: len(prices) - horizon] = np.sqrt(
            np.convolve(
                daily[1:] ** 2,
                np.ones(horizon, dtype=float),
                mode="valid",
            )
        )

    persistence = np.full(len(prices), np.nan, dtype=float)
    rolling = np.full(len(prices), np.nan, dtype=float)
    ewma = np.full(len(prices), np.nan, dtype=float)
    variance_state = np.nan
    for origin in range(1, len(prices)):
        latest_observation = daily[origin - 1]
        if np.isfinite(latest_observation):
            squared_return = float(latest_observation**2)
            variance_state = (
                squared_return
                if not np.isfinite(variance_state)
                else ewma_decay * variance_state + (1 - ewma_decay) * squared_return
            )
        if origin > 1:
            latest = daily[max(1, origin - horizon) : origin]
            persistence[origin] = float(np.sqrt(np.sum(latest**2)))
            rolling_returns = daily[max(1, origin - rolling_window) : origin]
            if len(rolling_returns) >= 2:
                rolling[origin] = float(
                    np.std(rolling_returns, ddof=1) * np.sqrt(horizon)
                )
            ewma[origin] = float(np.sqrt(max(variance_state, 0.0) * horizon))

    return pd.DataFrame(
        {
            "original_timeline_index": np.arange(len(prices), dtype=int),
            "future_realized_volatility": future_rv,
            "persistence_volatility_forecast": persistence,
            "rolling_volatility_forecast": rolling,
            "ewma_volatility_forecast": ewma,
        }
    )


def volatility_baseline_forecasts_sparse(
    close_by_canonical_index: Iterable[float],
    horizon: int,
    *,
    rolling_window: int = 20,
    ewma_decay: float = 0.94,
) -> pd.DataFrame:
    """Past-only volatility baselines that preserve gaps in canonical rows.

    EWMA state resets at a missing adjacent close; persistence and rolling
    forecasts are unavailable unless their full return windows are observed.
    """
    prices = np.asarray(list(close_by_canonical_index), dtype=float)
    if (
        prices.ndim != 1
        or len(prices) < 2
        or np.isinf(prices).any()
        or (prices[np.isfinite(prices)] <= 0).any()
    ):
        raise ValueError(
            "canonical close vector must contain positive finite values or missing rows"
        )
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if (
        isinstance(rolling_window, bool)
        or not isinstance(rolling_window, int)
        or rolling_window < 2
    ):
        raise ValueError("rolling_window must be an integer >= 2")
    if not np.isfinite(ewma_decay) or not 0 < ewma_decay < 1:
        raise ValueError("ewma_decay must lie strictly between 0 and 1")

    daily = np.full(len(prices), np.nan, dtype=float)
    adjacent = np.isfinite(prices[1:]) & np.isfinite(prices[:-1])
    daily[1:][adjacent] = np.log(prices[1:][adjacent] / prices[:-1][adjacent])
    future_rv = np.full(len(prices), np.nan, dtype=float)
    persistence = np.full(len(prices), np.nan, dtype=float)
    rolling = np.full(len(prices), np.nan, dtype=float)
    ewma = np.full(len(prices), np.nan, dtype=float)
    variance_state = np.nan
    for origin in range(len(prices)):
        future = daily[origin + 1 : origin + horizon + 1]
        if len(future) == horizon and np.isfinite(future).all():
            future_rv[origin] = float(np.sqrt(np.square(future).sum()))
        latest = daily[origin]
        if np.isfinite(latest):
            variance_state = (
                float(latest**2)
                if not np.isfinite(variance_state)
                else ewma_decay * variance_state + (1 - ewma_decay) * float(latest**2)
            )
        else:
            variance_state = np.nan
        past_horizon = daily[max(1, origin - horizon + 1) : origin + 1]
        past_window = daily[max(1, origin - rolling_window + 1) : origin + 1]
        if len(past_horizon) == horizon and np.isfinite(past_horizon).all():
            persistence[origin] = float(np.sqrt(np.square(past_horizon).sum()))
        if len(past_window) == rolling_window and np.isfinite(past_window).all():
            rolling[origin] = float(np.std(past_window, ddof=1) * np.sqrt(horizon))
        if np.isfinite(variance_state):
            ewma[origin] = float(np.sqrt(max(variance_state, 0.0) * horizon))

    return pd.DataFrame(
        {
            "canonical_timeline_index": np.arange(len(prices), dtype=int),
            "future_realized_volatility": future_rv,
            "persistence_volatility_forecast": persistence,
            "rolling_volatility_forecast": rolling,
            "ewma_volatility_forecast": ewma,
        }
    )


def invert_volatility_normalized_forecast(
    predicted_normalized_return: Iterable[float],
    ex_ante_volatility_scale: Iterable[float],
) -> np.ndarray:
    """Map normalized forecasts back to raw log-return units at each origin."""
    prediction = np.asarray(list(predicted_normalized_return), dtype=float)
    scale = np.asarray(list(ex_ante_volatility_scale), dtype=float)
    if prediction.ndim != 1 or prediction.shape != scale.shape:
        raise ValueError("normalized prediction and ex-ante scale vectors must align")
    if (np.isfinite(scale) & (scale <= 0)).any():
        raise ValueError("finite ex-ante scales must be positive")
    return prediction * scale


def _finite_aligned(
    actual: Iterable[float], predicted: Iterable[float]
) -> tuple[np.ndarray, np.ndarray]:
    y, p = (
        np.asarray(list(actual), dtype=float),
        np.asarray(list(predicted), dtype=float),
    )
    if y.ndim != 1 or y.shape != p.shape:
        raise ValueError(
            "actual and predicted values must be aligned one-dimensional vectors"
        )
    mask = np.isfinite(y) & np.isfinite(p)
    if not mask.any():
        raise ValueError("at least one finite aligned observation is required")
    return y[mask], p[mask]


def return_forecast_metrics(
    actual: Iterable[float],
    predicted: Iterable[float],
    *,
    historical_mean_forecast: float | None = None,
) -> dict[str, float | int]:
    """Score raw log-return forecasts against zero and a training-only mean.

    ``historical_mean_forecast`` must be estimated from the corresponding
    training partition. If omitted, its comparison is unavailable; using the
    evaluation sample mean here would create an oracle baseline.
    """
    y, p = _finite_aligned(actual, predicted)
    errors = p - y
    y_sd = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
    p_sd = float(np.std(p, ddof=1)) if len(p) > 1 else 0.0
    corr = (
        float(np.corrcoef(y, p)[0, 1])
        if len(y) > 1 and y_sd > 0 and p_sd > 0
        else np.nan
    )
    if len(y) > 1 and p_sd > 0:
        design = np.column_stack([np.ones(len(p)), p])
        intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    else:
        intercept, slope = np.nan, np.nan
    return {
        "n": int(len(y)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(np.abs(errors))),
        "forecast_correlation": corr,
        "prediction_bias": float(errors.mean()),
        "forecast_std": p_sd,
        "actual_std": y_sd,
        "forecast_to_actual_dispersion_ratio": p_sd / y_sd if y_sd else np.nan,
        "calibration_intercept": float(intercept),
        "calibration_slope": float(slope),
        "directional_accuracy": float(np.mean((p > 0) == (y > 0))),
        "always_positive_accuracy": float(np.mean(y > 0)),
        "zero_return_rmse": float(np.sqrt(np.mean(y**2))),
        "historical_mean_rmse": (
            float(np.sqrt(np.mean((y - historical_mean_forecast) ** 2)))
            if historical_mean_forecast is not None
            and np.isfinite(historical_mean_forecast)
            else np.nan
        ),
    }


def conditional_return_by_prediction_quantile(
    actual: Iterable[float],
    predicted: Iterable[float],
    *,
    bins: int = 5,
) -> pd.DataFrame:
    """Return empirical outcomes within forecast-quantile bins (descriptive only)."""
    y, p = _finite_aligned(actual, predicted)
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2 or len(y) < bins:
        raise ValueError("bins must be >=2 and no greater than the sample size")
    labels = pd.qcut(pd.Series(p).rank(method="first"), q=bins, labels=False)
    rows = []
    for group in range(bins):
        mask = labels.to_numpy() == group
        rows.append(
            {
                "prediction_quantile": group + 1,
                "n": int(mask.sum()),
                "mean_prediction": float(p[mask].mean()),
                "mean_actual_return": float(y[mask].mean()),
                "median_actual_return": float(np.median(y[mask])),
                "positive_return_rate": float(np.mean(y[mask] > 0)),
            }
        )
    return pd.DataFrame(rows)


def fit_linear_calibrator(
    actual_calibration: Iterable[float], predicted_calibration: Iterable[float]
) -> dict[str, float | str]:
    """Fit y=a+b*p on inner/cross-fitted calibration rows only."""
    y, p = _finite_aligned(actual_calibration, predicted_calibration)
    if len(y) < 3 or np.std(p) == 0:
        raise ValueError(
            "linear calibration requires >=3 rows and nonconstant predictions"
        )
    intercept, slope = np.linalg.lstsq(
        np.column_stack([np.ones(len(p)), p]), y, rcond=None
    )[0]
    return {
        "method": "linear",
        "intercept": float(intercept),
        "slope": float(slope),
        "n_calibration": len(y),
    }


def fit_shrinkage_calibrator(
    actual_calibration: Iterable[float],
    predicted_calibration: Iterable[float],
    *,
    prior_strength: float = 20.0,
) -> dict[str, float | str]:
    """Shrink the inner-fit OLS calibration slope toward zero by a fixed prior."""
    y, p = _finite_aligned(actual_calibration, predicted_calibration)
    if (
        len(y) < 3
        or np.std(p) == 0
        or not np.isfinite(prior_strength)
        or prior_strength < 0
    ):
        raise ValueError(
            "shrinkage calibration needs variable forecasts, >=3 rows, and nonnegative prior_strength"
        )
    covariance = float(np.mean((p - p.mean()) * (y - y.mean())))
    variance = float(np.mean((p - p.mean()) ** 2))
    ols_slope = covariance / variance
    slope = ols_slope * len(y) / (len(y) + prior_strength)
    intercept = float(y.mean() - slope * p.mean())
    return {
        "method": "shrinkage",
        "intercept": intercept,
        "slope": float(slope),
        "unshrunk_slope": float(ols_slope),
        "prior_strength": float(prior_strength),
        "n_calibration": len(y),
    }


def fit_variance_scaler(
    actual_calibration: Iterable[float], predicted_calibration: Iterable[float]
) -> dict[str, float | str]:
    """Match forecast and observed calibration-set means and standard deviations."""
    y, p = _finite_aligned(actual_calibration, predicted_calibration)
    if len(y) < 2 or np.std(p, ddof=1) == 0:
        raise ValueError(
            "variance scaling requires >=2 rows and nonconstant predictions"
        )
    scale = float(np.std(y, ddof=1) / np.std(p, ddof=1))
    return {
        "method": "variance_scaling",
        "intercept": float(y.mean() - scale * p.mean()),
        "slope": scale,
        "n_calibration": len(y),
    }


def apply_calibrator(
    predicted: Iterable[float], calibration: Mapping[str, Any]
) -> np.ndarray:
    """Apply a fitted affine calibration without refitting on evaluation rows."""
    p = np.asarray(list(predicted), dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all():
        raise ValueError("predictions must be a finite one-dimensional vector")
    if "intercept" not in calibration or "slope" not in calibration:
        raise ValueError("calibration must contain fitted intercept and slope")
    return float(calibration["intercept"]) + float(calibration["slope"]) * p


def classification_forecast_metrics(
    actual_direction: Iterable[float], predicted_probability: Iterable[float]
) -> dict[str, float | int]:
    """Score binary direction probabilities against prevalence and always-positive."""
    y = np.asarray(list(actual_direction), dtype=float)
    p = np.asarray(list(predicted_probability), dtype=float)
    if (
        y.ndim != 1
        or y.shape != p.shape
        or len(y) == 0
        or not np.isfinite(y).all()
        or not np.isfinite(p).all()
        or not np.isin(y, [0, 1]).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError(
            "direction labels must be binary and probabilities aligned in [0,1]"
        )
    hard = p >= 0.5
    always_positive = np.ones(len(y), dtype=int)
    return {
        "n": int(len(y)),
        "log_loss": float(log_loss(y, np.column_stack([1 - p, p]), labels=[0, 1])),
        "brier_score": float(np.mean((p - y) ** 2)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, hard)),
        "directional_accuracy": float(np.mean(hard == y)),
        "positive_rate": float(y.mean()),
        "always_positive_accuracy": float(np.mean(always_positive == y)),
        "always_positive_balanced_accuracy": float(
            balanced_accuracy_score(y, always_positive)
        ),
        "always_positive_brier_score": float(np.mean((always_positive - y) ** 2)),
    }


def classification_reliability(
    actual_direction: Iterable[float],
    predicted_probability: Iterable[float],
    *,
    bins: int = 10,
) -> pd.DataFrame:
    """Quantile-binned reliability points for a binary classifier."""
    y = np.asarray(list(actual_direction), dtype=float)
    p = np.asarray(list(predicted_probability), dtype=float)
    if y.shape != p.shape or y.ndim != 1 or len(y) < bins or bins < 2:
        raise ValueError(
            "reliability inputs must align and contain at least one row per bin"
        )
    if (
        not np.isfinite(y).all()
        or not np.isfinite(p).all()
        or not np.isin(y, [0, 1]).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError(
            "reliability inputs must be finite binary labels and probabilities in [0,1]"
        )
    codes = pd.qcut(pd.Series(p).rank(method="first"), q=bins, labels=False)
    return pd.DataFrame(
        [
            {
                "bin": i + 1,
                "n": int((codes == i).sum()),
                "mean_probability": float(p[codes.to_numpy() == i].mean()),
                "observed_positive_rate": float(y[codes.to_numpy() == i].mean()),
            }
            for i in range(bins)
        ]
    )


def volatility_forecast_metrics(
    actual_realized_volatility: Iterable[float], predicted_volatility: Iterable[float]
) -> dict[str, float | int]:
    """Score nonnegative volatility forecasts with QLIKE and absolute/squared error."""
    y, p = _finite_aligned(actual_realized_volatility, predicted_volatility)
    if (y < 0).any() or (p < 0).any():
        raise ValueError("volatility values must be nonnegative")
    floor = np.finfo(float).tiny
    actual_variance = np.maximum(y**2, floor)
    predicted_variance = np.maximum(p**2, floor)
    return {
        "n": int(len(y)),
        "volatility_mae": float(np.mean(np.abs(y - p))),
        "volatility_rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "qlike": float(
            np.mean(np.log(predicted_variance) + actual_variance / predicted_variance)
        ),
        "mean_actual_volatility": float(y.mean()),
        "mean_predicted_volatility": float(p.mean()),
        "volatility_bias": float(np.mean(p - y)),
    }


def quantile_forecast_metrics(
    actual: Iterable[float], predictions: Mapping[float, Iterable[float]]
) -> pd.DataFrame:
    """Pinball loss by quantile, plus central 80%/90% interval quality when present."""
    quantiles = sorted(float(q) for q in predictions)
    if (
        not quantiles
        or any(q <= 0 or q >= 1 for q in quantiles)
        or len(set(quantiles)) != len(quantiles)
    ):
        raise ValueError(
            "prediction quantiles must be unique values strictly between 0 and 1"
        )
    y = np.asarray(list(actual), dtype=float)
    rows = []
    forecast_values = {}
    for q in quantiles:
        p = np.asarray(list(predictions[q]), dtype=float)
        if (
            y.ndim != 1
            or p.shape != y.shape
            or not np.isfinite(y).all()
            or not np.isfinite(p).all()
        ):
            raise ValueError(
                "each quantile prediction must be finite and align with actual values"
            )
        error = y - p
        rows.append(
            {
                "quantile": q,
                "n": int(len(y)),
                "pinball_loss": float(np.mean(np.maximum(q * error, (q - 1) * error))),
            }
        )
        forecast_values[q] = p
    for lower, upper in ((0.05, 0.95), (0.10, 0.90)):
        if lower in forecast_values and upper in forecast_values:
            lo, hi = forecast_values[lower], forecast_values[upper]
            if (lo > hi).any():
                raise ValueError(
                    f"crossing quantiles for interval {lower:.0%}-{upper:.0%}"
                )
            coverage = float(np.mean((y >= lo) & (y <= hi)))
            width = float(np.mean(hi - lo))
            for row in rows:
                row[f"interval_{int(lower * 100)}_{int(upper * 100)}_coverage"] = (
                    coverage
                )
                row[f"interval_{int(lower * 100)}_{int(upper * 100)}_width"] = width
    return pd.DataFrame(rows)


def fit_volatility_regime_thresholds(
    training_volatility: Iterable[float],
    *,
    low_quantile: float = 0.25,
    high_quantile: float = 0.75,
) -> dict[str, float | int]:
    """Learn regime cuts from training history; apply unchanged to later rows."""
    train = np.asarray(list(training_volatility), dtype=float)
    train = train[np.isfinite(train)]
    if len(train) < 20 or not 0 < low_quantile < high_quantile < 1 or (train < 0).any():
        raise ValueError(
            "regime fitting needs >=20 nonnegative training volatilities and ordered quantiles"
        )
    return {
        "low_threshold": float(np.quantile(train, low_quantile)),
        "high_threshold": float(np.quantile(train, high_quantile)),
        "low_quantile": float(low_quantile),
        "high_quantile": float(high_quantile),
        "training_n": int(len(train)),
    }


def apply_volatility_regimes(
    volatility: Iterable[float], thresholds: Mapping[str, Any]
) -> np.ndarray:
    """Apply training-derived low/middle/high volatility boundaries."""
    values = np.asarray(list(volatility), dtype=float)
    low, high = float(thresholds["low_threshold"]), float(thresholds["high_threshold"])
    if (
        not np.isfinite([low, high]).all()
        or low > high
        or (values[np.isfinite(values)] < 0).any()
    ):
        raise ValueError("invalid training thresholds or negative volatility")
    labels = np.full(len(values), "unavailable", dtype=object)
    finite = np.isfinite(values)
    labels[finite & (values <= low)] = "low_volatility"
    labels[finite & (values > low) & (values < high)] = "medium_volatility"
    labels[finite & (values >= high)] = "high_volatility"
    return labels


def _safe_autocorrelation(values: Iterable[float], lag: int) -> float:
    x = np.asarray(list(values), dtype=float)
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1 or len(x) <= lag:
        return np.nan
    left, right = x[:-lag], x[lag:]
    finite = np.isfinite(left) & np.isfinite(right)
    left, right = left[finite], right[finite]
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return np.nan
    return float(np.corrcoef(left, right)[0, 1])


def target_distribution_summary(
    values: Iterable[float], *, label: str
) -> dict[str, float | int | str]:
    """Describe finite target distribution, tails, and conditional dependence."""
    raw = np.asarray(list(values), dtype=float)
    x = raw[np.isfinite(raw)]
    if len(x) < 3:
        raise ValueError(
            "distribution summary requires at least three finite observations"
        )
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    result: dict[str, float | int | str] = {
        "target": label,
        "n": int(len(x)),
        "missing_n": int(len(raw) - len(x)),
        "mean": mean,
        "median": float(np.median(x)),
        "std": sd,
        "skewness": float(skew(x, bias=False)),
        "excess_kurtosis": float(kurtosis(x, fisher=True, bias=False)),
        "positive_fraction": float(np.mean(x > 0)),
        "negative_fraction": float(np.mean(x < 0)),
        "zero_fraction": float(np.mean(x == 0)),
        "fraction_beyond_3sd": float(np.mean(np.abs(x - mean) > 3 * sd)) if sd else 0.0,
    }
    for q in (0.001, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 0.999):
        result[f"q{q:g}"] = float(np.quantile(x, q))
    for lag in (1, 5, 20):
        result[f"autocorrelation_lag_{lag}"] = _safe_autocorrelation(raw, lag)
    result["absolute_return_autocorrelation_lag_1"] = _safe_autocorrelation(
        np.abs(raw), 1
    )
    result["squared_return_autocorrelation_lag_1"] = _safe_autocorrelation(raw**2, 1)
    return result


def target_distribution_tables(
    close: Iterable[float],
    *,
    boundary: int = 2064,
    horizons: tuple[int, ...] = (1, 5, 20),
    volatility_window: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize training-only target distributions and serial dependence.

    Every included origin satisfies ``origin + horizon < boundary``. Results
    include the complete development prefix and three chronological subperiods
    to expose distribution shifts without looking at the inspected holdout.
    """
    prices = np.asarray(list(close), dtype=float)
    if (
        isinstance(boundary, bool)
        or not isinstance(boundary, (int, np.integer))
        or boundary < 2
        or boundary > len(prices)
    ):
        raise ValueError(
            "boundary must be an integer within the supplied canonical timeline"
        )
    targets = construct_gold_targets(
        prices,
        horizons,
        volatility_window=volatility_window,
    )
    summary_rows: list[dict[str, Any]] = []
    autocorrelation_rows: list[dict[str, Any]] = []
    target_kinds = (
        "raw_log_return",
        "volatility_normalized_return",
        "direction",
        "future_realized_volatility",
    )
    origin_blocks = np.array_split(np.arange(boundary, dtype=int), 3)
    for horizon in horizons:
        eligible = np.arange(max(boundary - horizon, 0), dtype=int)
        if len(eligible) < 3:
            continue
        segments = [
            ("development", eligible),
            *(
                (name, block)
                for name, block in zip(("early", "middle", "late"), origin_blocks)
            ),
        ]
        # Subperiod endpoints are also purged by this horizon-specific mask.
        segments = [(name, rows[rows + horizon < boundary]) for name, rows in segments]
        for kind in target_kinds:
            column = f"{kind}_h{horizon}"
            if column not in targets:
                continue
            for segment, rows in segments:
                if len(rows) < 3:
                    continue
                values = targets.loc[rows, column].to_numpy(float)
                finite = np.isfinite(values)
                if finite.sum() < 3:
                    continue
                label = f"{kind}_h{horizon}_{segment}"
                summary = target_distribution_summary(values, label=label)
                summary.update(
                    {
                        "horizon": horizon,
                        "segment": segment,
                        "origin_start": int(rows[0]),
                        "origin_end_exclusive": int(rows[-1] + 1),
                        "strict_boundary": int(boundary),
                    }
                )
                summary_rows.append(summary)
                autocorrelation_rows.append(
                    {
                        "target": label,
                        "horizon": horizon,
                        "segment": segment,
                        "n": int(finite.sum()),
                        "origin_start": int(rows[0]),
                        "origin_end_exclusive": int(rows[-1] + 1),
                        "autocorrelation_lag_1": _safe_autocorrelation(values, 1),
                        "autocorrelation_lag_5": _safe_autocorrelation(values, 5),
                        "autocorrelation_lag_20": _safe_autocorrelation(values, 20),
                        "absolute_autocorrelation_lag_1": _safe_autocorrelation(
                            np.abs(values), 1
                        ),
                        "absolute_autocorrelation_lag_5": _safe_autocorrelation(
                            np.abs(values), 5
                        ),
                        "squared_autocorrelation_lag_1": _safe_autocorrelation(
                            np.square(values), 1
                        ),
                        "squared_autocorrelation_lag_5": _safe_autocorrelation(
                            np.square(values), 5
                        ),
                        "strict_boundary": int(boundary),
                    }
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(autocorrelation_rows)


def write_target_distribution_artifacts(
    close: Iterable[float],
    output_dir: str | Path,
    *,
    boundary: int = 2064,
    horizons: tuple[int, ...] = (1, 5, 20),
    volatility_window: int = 20,
) -> dict[str, Path]:
    """Write deterministic target-distribution CSVs under a run directory."""
    summary, autocorrelation = target_distribution_tables(
        close,
        boundary=boundary,
        horizons=horizons,
        volatility_window=volatility_window,
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "target_distribution_summary": output / "target_distribution_summary.csv",
        "target_autocorrelation": output / "target_autocorrelation.csv",
    }
    summary.to_csv(
        paths["target_distribution_summary"], index=False, float_format="%.17g"
    )
    autocorrelation.to_csv(
        paths["target_autocorrelation"], index=False, float_format="%.17g"
    )
    return paths


def return_metrics_by_regime(
    actual: Iterable[float],
    predicted: Iterable[float],
    regimes: Iterable[str],
    *,
    historical_mean_forecast: float | None = None,
) -> pd.DataFrame:
    """Score aligned return forecasts in precomputed training-derived regimes."""
    y = np.asarray(list(actual), dtype=float)
    p = np.asarray(list(predicted), dtype=float)
    labels = np.asarray(list(regimes), dtype=object)
    if y.ndim != 1 or p.shape != y.shape or labels.shape != y.shape:
        raise ValueError("actual returns, predictions, and regime labels must align")
    valid = np.isfinite(y) & np.isfinite(p) & pd.notna(labels)
    valid &= labels != "unavailable"
    if not valid.any():
        raise ValueError(
            "at least one aligned observation with an available regime is required"
        )
    rows = []
    for label in sorted(set(labels[valid].astype(str))):
        mask = valid & (labels.astype(str) == label)
        metrics = return_forecast_metrics(
            y[mask],
            p[mask],
            historical_mean_forecast=historical_mean_forecast,
        )
        rows.append({"regime": label, **metrics})
    return pd.DataFrame(rows)
