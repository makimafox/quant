"""Volatility and return-distribution diagnostics for EDA runs."""

from __future__ import annotations

import warnings as python_warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _hac_mean_test(values: np.ndarray, lags: int) -> tuple[float | None, float | None]:
    """Normal-approximation HAC test of a paired loss differential mean."""
    values = np.asarray(values, dtype=float)
    if len(values) < 3 or not np.isfinite(values).all():
        return None, None
    centered = values - values.mean()
    n = len(centered)
    long_run_variance = float(np.dot(centered, centered) / n)
    max_lag = min(max(0, lags), n - 1)
    for lag in range(1, max_lag + 1):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / n)
        long_run_variance += 2 * (1 - lag / (max_lag + 1)) * covariance
    if long_run_variance <= 0:
        return None, None
    statistic = float(values.mean() / np.sqrt(long_run_variance / n))
    return statistic, float(2 * stats.norm.sf(abs(statistic)))


def _holm_adjust(results: list[dict[str, Any]]) -> None:
    """Adjust across the declared candidate family; unavailable tests count as p=1."""
    tested = []
    for index, item in enumerate(results):
        raw_p = item.get("validation_loss_p_value", item.get("raw_p_value"))
        effective_p = (
            raw_p
            if raw_p is not None and np.isfinite(raw_p) and 0 <= raw_p <= 1
            else 1.0
        )
        item["holm_adjustment_input_p_value"] = float(effective_p)
        item["holm_adjustment_input_status"] = (
            "reported_p_value"
            if effective_p != 1.0 or raw_p == 1.0
            else "conservative_p_equals_1_unavailable"
        )
        tested.append((index, float(effective_p)))
    tested.sort(key=lambda pair: (pair[1], pair[0]))
    running = 0.0
    total = len(tested)
    for rank, (index, p_value) in enumerate(tested):
        running = max(running, min(1.0, (total - rank) * p_value))
        results[index]["validation_loss_p_value_holm"] = running


def _fit_garch11(returns: pd.Series) -> tuple[dict[str, Any], pd.Series]:
    """Compare Gaussian and Student-t GARCH(1,1) in-sample likelihood diagnostics."""
    volatility = pd.Series(np.nan, index=returns.index, dtype=float)
    clean = returns.dropna().astype(float)
    if len(clean) < 100:
        return (
            {
                "status": "skipped",
                "reason": "at least 100 returns are required for GARCH(1,1) estimation",
            },
            volatility,
        )
    values = clean.to_numpy(dtype=float)
    mean = float(values.mean())
    centered = values - mean
    sample_variance = float(np.var(centered, ddof=1))
    if not np.isfinite(sample_variance) or sample_variance <= 0:
        return (
            {"status": "skipped", "reason": "returns have zero or invalid variance"},
            volatility,
        )

    def unpack(theta: np.ndarray) -> tuple[float, float, float]:
        omega = sample_variance * np.exp(np.clip(theta[0], -20, 5))
        alpha = 1 / (1 + np.exp(-np.clip(theta[1], -12, 12)))
        beta_fraction = 1 / (1 + np.exp(-np.clip(theta[2], -12, 12)))
        beta = (1 - alpha) * beta_fraction
        return float(omega), float(alpha), float(beta)

    def conditional_variance(theta: np.ndarray) -> np.ndarray:
        omega, alpha, beta = unpack(theta)
        variance = np.empty(len(centered), dtype=float)
        variance[0] = sample_variance
        for index in range(1, len(centered)):
            variance[index] = (
                omega + alpha * centered[index - 1] ** 2 + beta * variance[index - 1]
            )
        return variance

    def gaussian_nll(theta: np.ndarray) -> float:
        variance = conditional_variance(theta)
        if not np.isfinite(variance).all() or (variance <= 0).any():
            return np.finfo(float).max / 100
        return float(
            0.5 * np.sum(np.log(2 * np.pi) + np.log(variance) + centered**2 / variance)
        )

    def student_t_nll(theta: np.ndarray) -> float:
        from scipy.special import gammaln

        variance = conditional_variance(theta[:3])
        degrees = 2 + np.exp(np.clip(theta[3], np.log(0.1), np.log(198)))
        if not np.isfinite(variance).all() or (variance <= 0).any():
            return np.finfo(float).max / 100
        constant = (
            gammaln((degrees + 1) / 2)
            - gammaln(degrees / 2)
            - 0.5 * np.log(np.pi * (degrees - 2))
        )
        log_density = (
            constant
            - 0.5 * np.log(variance)
            - ((degrees + 1) / 2) * np.log1p(centered**2 / (variance * (degrees - 2)))
        )
        return float(-np.sum(log_density))

    try:
        from scipy.optimize import minimize

        alpha_start, beta_start = 0.05, 0.9
        beta_fraction_start = beta_start / (1 - alpha_start)
        initial = np.array(
            [
                np.log(0.05),
                np.log(alpha_start / (1 - alpha_start)),
                np.log(beta_fraction_start / (1 - beta_fraction_start)),
            ]
        )
        options = {"maxiter": 3000, "ftol": 1e-12}
        gaussian_fit = minimize(
            gaussian_nll,
            initial,
            method="L-BFGS-B",
            bounds=[(-20, 5), (-12, 12), (-12, 12)],
            options=options,
        )
        student_fit = minimize(
            student_t_nll,
            np.r_[initial, np.log(6)],
            method="L-BFGS-B",
            bounds=[(-20, 5), (-12, 12), (-12, 12), (np.log(0.1), np.log(198))],
            options=options,
        )
        n = len(clean)
        fits: dict[str, dict[str, Any]] = {}
        for distribution, fitted, parameter_count in (
            ("gaussian", gaussian_fit, 4),
            ("student_t", student_fit, 5),
        ):
            if not fitted.success:
                fits[distribution] = {
                    "status": "skipped",
                    "reason": str(fitted.message),
                }
                continue
            omega, alpha, beta = unpack(fitted.x[:3])
            log_likelihood = -float(fitted.fun)
            row = {
                "status": "completed",
                "distribution": distribution,
                "omega": omega,
                "alpha_1": alpha,
                "beta_1": beta,
                "persistence": alpha + beta,
                "unconditional_volatility": float(np.sqrt(omega / (1 - alpha - beta))),
                "log_likelihood": log_likelihood,
                "aic": 2 * parameter_count - 2 * log_likelihood,
                "bic": np.log(n) * parameter_count - 2 * log_likelihood,
                "converged": True,
            }
            if distribution == "student_t":
                row["degrees_of_freedom"] = float(2 + np.exp(fitted.x[3]))
            fits[distribution] = row
        completed = [row for row in fits.values() if row.get("status") == "completed"]
        if not completed:
            return (
                {
                    "status": "skipped",
                    "reason": "neither GARCH optimizer converged",
                    "models": fits,
                },
                volatility,
            )
        selected = min(completed, key=lambda row: row["bic"])
        fitted = gaussian_fit if selected["distribution"] == "gaussian" else student_fit
        variance = conditional_variance(fitted.x[:3])
        volatility.loc[clean.index] = np.sqrt(variance)
        return (
            {
                "status": "completed",
                "model": f"{selected['distribution']} GARCH(1,1) on demeaned native log returns",
                "observations": n,
                "mean_return": mean,
                **selected,
                "models": fits,
                "distribution_comparison": {
                    "criterion": "minimum in-sample BIC",
                    "selected_distribution": selected["distribution"],
                    "interpretation": "descriptive in-sample comparison; not an out-of-sample distribution selection",
                },
                "limitations": [
                    "in-sample volatility diagnostic; not an out-of-sample forecast or candidate trading feature",
                    "distribution choice is in-sample; parameter uncertainty and robust standard errors are not reported",
                    "feed units and timestamp availability remain unverified",
                ],
            },
            volatility,
        )
    except Exception as exc:
        return (
            {"status": "skipped", "reason": f"GARCH(1,1) estimation failed: {exc}"},
            volatility,
        )


def _holm_adjust_garch_folds(folds: list[dict[str, Any]]) -> None:
    family = [
        {
            "status": fold.get("status"),
            "validation_loss_p_value": fold.get("qlike_improvement_p_value"),
        }
        for fold in folds
    ]
    _holm_adjust(family)
    for fold, adjusted in zip(folds, family):
        fold["qlike_improvement_adjustment_input_p_value"] = adjusted[
            "holm_adjustment_input_p_value"
        ]
        fold["qlike_improvement_adjustment_input_status"] = adjusted[
            "holm_adjustment_input_status"
        ]
        fold["qlike_improvement_p_value_holm"] = adjusted[
            "validation_loss_p_value_holm"
        ]


def _garch_volatility_walk_forward(
    frame: pd.DataFrame, folds: list[tuple[pd.DataFrame, pd.DataFrame]], horizon: int
) -> dict[str, Any]:
    """Compare one-step GARCH variance forecasts with a training variance baseline."""
    if horizon != 1:
        return {
            "status": "skipped",
            "reason": "GARCH variance scoring currently requires a one-observation target horizon",
        }
    ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    returns = np.log(ordered["close"] / ordered["close"].shift(1)).to_numpy(dtype=float)
    timestamps = pd.to_datetime(ordered["timestamp"], utc=True)
    timestamp_position = {
        timestamp: index for index, timestamp in enumerate(timestamps)
    }
    folds_result = []
    for fold_index, (train, validation) in enumerate(folds, start=1):
        train_end = pd.to_datetime(train["timestamp"].max(), utc=True)
        training_returns = (
            pd.Series(returns[timestamps <= train_end]).dropna().reset_index(drop=True)
        )
        fitted, _ = _fit_garch11(training_returns)
        if fitted.get("status") != "completed":
            folds_result.append(
                {
                    "fold": fold_index,
                    "status": "skipped",
                    "reason": fitted.get("reason", "GARCH fit failed"),
                }
            )
            continue
        sample_variance = float(training_returns.var(ddof=1))
        centered = np.nan_to_num(
            returns - fitted["mean_return"], nan=0.0, posinf=0.0, neginf=0.0
        )
        conditional_variance = np.empty(len(returns), dtype=float)
        conditional_variance[0] = sample_variance
        for index in range(1, len(returns)):
            conditional_variance[index] = (
                fitted["omega"]
                + fitted["alpha_1"] * centered[index - 1] ** 2
                + fitted["beta_1"] * conditional_variance[index - 1]
            )
        origins = [
            timestamp_position.get(pd.to_datetime(timestamp, utc=True))
            for timestamp in validation["timestamp"]
        ]
        usable = [
            (row_index, origin)
            for row_index, origin in enumerate(origins)
            if origin is not None
            and origin + 1 < len(returns)
            and np.isfinite(validation.iloc[row_index][f"future_log_return_{horizon}"])
        ]
        if len(usable) < 10:
            folds_result.append(
                {
                    "fold": fold_index,
                    "status": "skipped",
                    "reason": "fewer than 10 aligned one-step volatility targets",
                }
            )
            continue
        actual = np.array(
            [
                validation.iloc[row_index][f"future_log_return_{horizon}"]
                for row_index, _ in usable
            ],
            dtype=float,
        )
        forecast = np.array(
            [conditional_variance[origin + 1] for _, origin in usable], dtype=float
        )
        forecast = np.maximum(forecast, np.finfo(float).tiny)
        baseline_variance = max(sample_variance, np.finfo(float).tiny)
        model_losses = np.log(forecast) + actual**2 / forecast
        baseline_losses = np.log(baseline_variance) + actual**2 / baseline_variance
        improvement_series = baseline_losses - model_losses
        model_qlike = float(model_losses.mean())
        baseline_qlike = float(baseline_losses.mean())
        hac_lags = min(20, max(1, int(len(improvement_series) ** 0.25)))
        hac_statistic, hac_p_value = _hac_mean_test(improvement_series, hac_lags)
        folds_result.append(
            {
                "fold": fold_index,
                "status": "completed",
                "distribution": fitted["distribution"],
                "training_rows": int(len(training_returns)),
                "validation_rows": int(len(actual)),
                "garch_qlike": model_qlike,
                "training_variance_baseline_qlike": baseline_qlike,
                "qlike_improvement": baseline_qlike - model_qlike,
                "qlike_improvement_hac_lags": hac_lags,
                "qlike_improvement_hac_statistic": _safe_float(hac_statistic),
                "qlike_improvement_p_value": _safe_float(hac_p_value),
                "persistence": fitted["persistence"],
                "validation_start": validation["timestamp"].iloc[0].isoformat(),
                "validation_end": validation["timestamp"].iloc[-1].isoformat(),
            }
        )
    completed = [row for row in folds_result if row["status"] == "completed"]
    _holm_adjust_garch_folds(folds_result)
    return {
        "status": "completed" if completed else "skipped",
        "target": "next_observation_squared_log_return",
        "scoring_rule": "QLIKE = log(forecast variance) + realized squared return / forecast variance; lower is better",
        "inference": "per-fold HAC normal approximation of paired QLIKE improvement; Holm adjusted across all configured folds, with unavailable p-values counted as 1.0; exploratory on previously inspected history",
        "selection_policy": "GARCH distribution is selected by training-only BIC separately inside each fold; no validation/diagnostic segment is used to fit parameters",
        "folds": folds_result,
        "limitations": [
            "one-step conditional variance diagnostic only",
            "recursive volatility state uses actually observed prior returns during validation",
            "no robust parameter uncertainty or executable trading interpretation",
        ],
    }


def _volatility_regime_metrics(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    actual: np.ndarray,
    prediction: np.ndarray,
    baseline_prediction: np.ndarray,
) -> dict[str, Any]:
    """Compute validation loss by state using a threshold learned on fold training data."""
    column = "volatility_20"
    if column not in train or column not in validation:
        return {"status": "skipped", "reason": "volatility_20 is unavailable"}
    threshold = float(train[column].quantile(0.75))
    high = validation[column].to_numpy(dtype=float) > threshold
    states = {}
    for name, mask in (("low_or_normal", ~high), ("high_volatility", high)):
        count = int(mask.sum())
        states[name] = {
            "validation_rows": count,
            "model_rmse": float(
                np.sqrt(np.mean((actual[mask] - prediction[mask]) ** 2))
            )
            if count
            else None,
            "training_mean_baseline_rmse": float(
                np.sqrt(np.mean((actual[mask] - baseline_prediction[mask]) ** 2))
            )
            if count
            else None,
            "improvement_vs_baseline": (
                float(
                    np.sqrt(np.mean((actual[mask] - baseline_prediction[mask]) ** 2))
                    - np.sqrt(np.mean((actual[mask] - prediction[mask]) ** 2))
                )
                if count
                else None
            ),
        }
    return {
        "status": "completed",
        "threshold_feature": column,
        "threshold_quantile": 0.75,
        "threshold_value_from_training_only": threshold,
        "state_rule": "high_volatility when validation volatility_20 exceeds the training-fold 75th percentile",
        "states": states,
    }


def _volatility_regime_diagnostics(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize persistence of the existing past-only high-volatility state."""
    required = {"timestamp", "volatility_20", "high_volatility_regime"}
    if not required.issubset(frame.columns):
        return {
            "status": "skipped",
            "reason": "past-only volatility state fields are unavailable",
        }
    rows = (
        frame[["timestamp", "volatility_20", "high_volatility_regime"]]
        .dropna()
        .sort_values("timestamp", kind="stable")
        .copy()
    )
    if rows.empty:
        return {
            "status": "skipped",
            "reason": "no rows have an available past-only volatility state",
        }
    rows["state"] = np.where(
        rows["high_volatility_regime"] > 0, "high_volatility", "low_or_normal"
    )
    state_names = ("low_or_normal", "high_volatility")
    state_counts = rows["state"].value_counts().reindex(state_names, fill_value=0)
    transitions = {
        source: {target: 0 for target in state_names} for source in state_names
    }
    for previous, current in zip(rows["state"].iloc[:-1], rows["state"].iloc[1:]):
        transitions[str(previous)][str(current)] += 1
    episode_id = rows["state"].ne(rows["state"].shift()).cumsum()
    episodes = (
        rows.assign(episode_id=episode_id)
        .groupby("episode_id", sort=False)
        .agg(
            state=("state", "first"),
            observations=("state", "size"),
            start=("timestamp", "first"),
            end=("timestamp", "last"),
        )
    )
    episodes["elapsed_calendar_days"] = (
        episodes["end"] - episodes["start"]
    ).dt.total_seconds() / 86400
    persistence = {}
    for state in state_names:
        state_episodes = episodes.loc[episodes["state"].eq(state)]
        lengths = state_episodes["observations"]
        elapsed = state_episodes["elapsed_calendar_days"]
        persistence[state] = {
            "episode_count": int(len(state_episodes)),
            "mean_episode_observations": _safe_float(lengths.mean())
            if len(lengths)
            else None,
            "median_episode_observations": _safe_float(lengths.median())
            if len(lengths)
            else None,
            "max_episode_observations": int(lengths.max()) if len(lengths) else None,
            "median_episode_elapsed_calendar_days": _safe_float(elapsed.median())
            if len(elapsed)
            else None,
        }
    return {
        "status": "completed",
        "definition": "high volatility when prior 20-observation sample volatility exceeds its trailing 75th percentile from up to 252 earlier observed volatility values (minimum 60); otherwise low/normal",
        "interpretation": "Descriptive persistence summary only; the quantile state is not a formal latent-state or structural-break model.",
        "observations": int(len(rows)),
        "date_start": rows["timestamp"].min().isoformat(),
        "date_end": rows["timestamp"].max().isoformat(),
        "state_counts": {state: int(state_counts[state]) for state in state_names},
        "state_fractions": {
            state: float(state_counts[state] / len(rows)) for state in state_names
        },
        "adjacent_observation_transition_counts": transitions,
        "episode_persistence": persistence,
    }


def _variance_break_diagnostics(
    frame: pd.DataFrame, min_segment: int = 60
) -> dict[str, Any]:
    """Locate the strongest single variance shift descriptively; do not infer a p-value."""
    returns = np.log(frame["close"] / frame["close"].shift(1))
    valid = returns.notna() & frame["timestamp"].notna()
    values = returns.loc[valid].to_numpy(dtype=float) ** 2
    timestamps = frame.loc[valid, "timestamp"].reset_index(drop=True)
    if min_segment < 2:
        raise ValueError("min_segment must be >= 2")
    if len(values) < min_segment * 2:
        return {
            "status": "skipped",
            "reason": f"at least {min_segment * 2} returns are required",
        }
    overall_mean = float(values.mean())
    centered = values - overall_mean
    bridge = np.cumsum(centered)
    candidates = np.arange(min_segment, len(values) - min_segment + 1)
    candidate_scores = bridge[candidates - 1]
    best_position = int(np.argmax(np.abs(candidate_scores)))
    split = int(candidates[best_position])
    left, right = values[:split], values[split:]
    left_mean, right_mean = float(left.mean()), float(right.mean())
    variance = float(values.var(ddof=1))
    normalized_cusum = (
        float(abs(candidate_scores[best_position]) / np.sqrt(len(values) * variance))
        if variance > 0
        else None
    )
    return {
        "status": "completed",
        "method": "maximum absolute centered CUSUM of squared native log returns with one candidate split",
        "observations": int(len(values)),
        "minimum_segment_observations": int(min_segment),
        "candidate_split_before_timestamp": timestamps.iloc[split].isoformat(),
        "left_observations": int(len(left)),
        "right_observations": int(len(right)),
        "left_mean_squared_return": left_mean,
        "right_mean_squared_return": right_mean,
        "right_to_left_mean_squared_return_ratio": _safe_float(right_mean / left_mean)
        if left_mean > 0
        else None,
        "maximum_absolute_centered_cusum": float(abs(candidate_scores[best_position])),
        "standardized_cusum_descriptive_statistic": normalized_cusum,
        "inference": "No p-value reported: serial dependence/volatility clustering and single-break date search invalidate a naive iid interpretation; candidate date is exploratory, not a confirmed break.",
    }


def _stationarity(returns: pd.Series) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    try:
        from statsmodels.tsa.stattools import adfuller, kpss
        from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

        clean = returns.dropna().astype(float)
        if len(clean) < 40:
            raise ValueError("at least 40 returns are required")
        with python_warnings.catch_warnings(record=True) as caught:
            python_warnings.simplefilter("always")
            adf = adfuller(clean, autolag="AIC", result_object=False)
            with np.errstate(invalid="ignore"):
                kpss_result = kpss(
                    clean, regression="c", nlags="auto", result_object=False
                )
            max_lag = min(20, max(1, len(clean) // 5))
            lb = acorr_ljungbox(
                clean**2,
                lags=[lag for lag in (5, 10, 20) if lag <= len(clean) // 5],
                return_df=True,
            )
            arch = het_arch(clean, nlags=max_lag, result_object=False)
        warnings.extend(
            f"Stationarity/volatility diagnostic warning: {item.message}"
            for item in caught
        )
        lb_hypotheses = [
            {
                "lag": int(lag),
                "raw_p_value": _safe_float(row.lb_pvalue),
                "validation_loss_p_value": _safe_float(row.lb_pvalue),
            }
            for lag, row in lb.iterrows()
        ]
        _holm_adjust(lb_hypotheses)
        lb_by_lag = {
            str(item["lag"]): {
                "statistic": _safe_float(lb.loc[item["lag"], "lb_stat"]),
                "p_value": item["raw_p_value"],
                "p_value_holm": item["validation_loss_p_value_holm"],
                "adjustment_input_p_value": item["holm_adjustment_input_p_value"],
                "adjustment_input_status": item["holm_adjustment_input_status"],
            }
            for item in lb_hypotheses
        }
        return (
            {
                "ADF": {
                    "statistic": _safe_float(adf[0]),
                    "p_value": _safe_float(adf[1]),
                    "null": "unit root",
                },
                "KPSS": {
                    "statistic": _safe_float(kpss_result[0]),
                    "p_value": _safe_float(kpss_result[1]),
                    "null": "level stationarity",
                },
                "Ljung_Box_squared_returns": lb_by_lag,
                "multiple_testing_adjustments": {
                    "Ljung_Box_squared_returns": {
                        "adjustment": "Holm-Bonferroni",
                        "family_scope": "all configured Ljung-Box tests of squared returns at the listed lags in this run",
                        "hypothesis_count": len(lb_hypotheses),
                        "unavailable_p_values_counted_as_one": sum(
                            item["raw_p_value"] is None for item in lb_hypotheses
                        ),
                        "hypotheses": [
                            {
                                "lag": item["lag"],
                                "raw_p_value": item["raw_p_value"],
                                "adjustment_input_p_value": item[
                                    "holm_adjustment_input_p_value"
                                ],
                                "adjustment_input_status": item[
                                    "holm_adjustment_input_status"
                                ],
                                "holm_adjusted_p_value": item[
                                    "validation_loss_p_value_holm"
                                ],
                            }
                            for item in lb_hypotheses
                        ],
                        "limitations": [
                            "adjustment is limited to configured squared-return Ljung-Box lags in this run; it does not correct other diagnostics or prior adaptive inspection"
                        ],
                    }
                },
                "ARCH_LM": {
                    "statistic": _safe_float(arch[0]),
                    "p_value": _safe_float(arch[1]),
                    "lags": max_lag,
                },
            },
            warnings,
        )
    except ImportError:
        warnings.append("Stationarity tests skipped: statsmodels is not installed")
        return ({}, warnings)
    except (
        Exception
    ) as exc:  # Diagnostics may be undefined for short or degenerate samples.
        warnings.append(f"Stationarity tests skipped: {exc}")
        return ({}, warnings)
