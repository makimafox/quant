"""Frozen-family univariate feature screening for development research.

Results are exploratory summaries, not evidence of alpha. Each feature is fit
inside purged chronological folds using training-only scaling. Separate frozen
families compare paired squared-error improvement with the training-mean
forecast and with zero/persistence baselines using Newey-West uncertainty.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from quant.eda.datasets import load_dataset
from quant.eda.validation.chronological import (
    create_purged_walk_forward_splits,
    holm_adjust,
)


def _hac_mean(
    values: Sequence[float], max_lag: int
) -> tuple[float, float, float, list[float] | None]:
    observations = np.asarray(values, dtype=float)
    n = len(observations)
    if n < 20 or not np.isfinite(observations).all():
        return float(np.mean(observations)) if n else 0.0, float("nan"), 1.0, None
    mean = float(np.mean(observations))
    centered = observations - mean
    lag_limit = min(max(0, int(max_lag)), n - 1)
    long_run = float(np.dot(centered, centered) / n)
    for lag in range(1, lag_limit + 1):
        gamma = float(np.dot(centered[lag:], centered[:-lag]) / n)
        long_run += 2.0 * (1.0 - lag / (lag_limit + 1.0)) * gamma
    standard_error = float(np.sqrt(max(long_run, 0.0) / n))
    if standard_error == 0:
        p_value = 0.0 if mean > 0 else 1.0
        interval = [mean, mean]
    else:
        p_value = float(2.0 * norm.sf(abs(mean / standard_error)))
        interval = [mean - 1.96 * standard_error, mean + 1.96 * standard_error]
    return mean, standard_error, p_value, interval


def _fit_univariate_ridge(
    train_x: np.ndarray, train_y: np.ndarray, validation_x: np.ndarray, alpha: float
) -> np.ndarray:
    center = float(np.mean(train_x))
    scale = float(np.std(train_x))
    if scale == 0:
        return np.full(len(validation_x), float(np.mean(train_y)))
    z_train = (train_x - center) / scale
    z_validation = (validation_x - center) / scale
    y_center = float(np.mean(train_y))
    coefficient = float(
        np.dot(z_train, train_y - y_center) / (np.dot(z_train, z_train) + alpha)
    )
    return y_center + coefficient * z_validation


def _nonoverlapping_paper_portfolio(
    prediction: np.ndarray,
    actual: np.ndarray,
    decision_times: Sequence[object],
    target_end_times: Sequence[object],
) -> dict[str, float | int]:
    """Aggregate a single-unit paper strategy while skipping active-label overlaps."""
    predictions = np.asarray(prediction, dtype=float)
    returns = np.asarray(actual, dtype=float)
    decisions = pd.to_datetime(pd.Series(decision_times), utc=True, errors="coerce")
    ends = pd.to_datetime(pd.Series(target_end_times), utc=True, errors="coerce")
    if (
        len(predictions) != len(returns)
        or len(predictions) != len(decisions)
        or len(predictions) != len(ends)
        or not np.isfinite(predictions).all()
        or not np.isfinite(returns).all()
        or decisions.isna().any()
        or ends.isna().any()
        or not decisions.is_monotonic_increasing
        or decisions.duplicated().any()
        or (ends < decisions).any()
    ):
        raise ValueError(
            "paper portfolio inputs must be finite, aligned, and chronologically valid"
        )
    active_position = 0.0
    active_until: pd.Timestamp | None = None
    gross_total = turnover = exposure_seconds = 0.0
    trade_count = skipped = 0
    accepted_ends: list[pd.Timestamp] = []
    for signal, realized, decision, target_end in zip(
        np.sign(predictions), returns, decisions, ends
    ):
        if (
            active_position != 0
            and active_until is not None
            and decision < active_until
        ):
            skipped += int(signal != 0)
            continue
        if (
            active_position != 0
            and active_until is not None
            and decision > active_until
        ):
            turnover += abs(active_position)
            active_position = 0.0
            active_until = None
        turnover += abs(float(signal) - active_position)
        if signal != 0:
            active_position = float(signal)
            active_until = target_end
            accepted_ends.append(target_end)
            gross_total += float(signal * realized)
            exposure_seconds += max(0.0, (target_end - decision).total_seconds())
            trade_count += 1
        else:
            active_position = 0.0
            active_until = None
    if active_position != 0:
        turnover += abs(active_position)
    span_seconds = 0.0
    if len(decisions):
        evaluation_end = max([decisions.iloc[-1], *accepted_ends])
        span_seconds = max(0.0, (evaluation_end - decisions.iloc[0]).total_seconds())
    return {
        "gross_return_sum": gross_total,
        "turnover_units": turnover,
        "trade_count": trade_count,
        "skipped_overlapping_signals": skipped,
        "time_in_market_fraction": min(1.0, exposure_seconds / span_seconds)
        if span_seconds > 0
        else 0.0,
    }


def _feature_decision(
    trial: Mapping[str, Any], *, mode: str, readiness: Mapping[str, Any], alpha: float
) -> tuple[str, str]:
    """Apply the frozen feature-status gates after statistical screening."""
    if mode == "engineering_demo":
        return (
            "EXPLORATORY",
            "Synthetic or exploratory development result; no verified market-data claim.",
        )
    if not readiness.get("source_verified") or not readiness.get("pit_verified"):
        return (
            "BLOCKED_PIT",
            "Source/PIT eligibility was not verified for this dataset.",
        )
    if not readiness.get("untouched_holdout_verified"):
        return (
            "HOLDOUT_NOT_AVAILABLE",
            "A genuine untouched holdout is not available for a model eligibility decision.",
        )
    comparisons = trial["naive_baseline_comparisons"]
    if comparisons and all(
        report.get("holm_adjusted_p_value", 1.0) <= alpha
        and report["mean_squared_error_improvement_vs_baseline"] > 0
        and report["folds_with_positive_improvement"] >= 2
        for report in comparisons.values()
    ):
        return "ELIGIBLE_FOR_MODELING", (
            "Exploratory development criteria passed; final untouched evaluation remains mandatory."
        )
    return (
        "REJECTED",
        "Frozen corrected significance, positive effect, or fold stability criterion failed.",
    )


def screen_feature_family(
    features: pd.DataFrame,
    targets: Mapping[int, pd.Series],
    decision_times: Sequence[object],
    label_end_times: Mapping[int, Sequence[object]],
    *,
    family_id: str,
    mode: str = "engineering_demo",
    validated_dataset_dirs: Mapping[int, str | Path] | None = None,
    n_splits: int = 3,
    min_train_fraction: float = 0.5,
    embargo_observations: int = 0,
    negative_control_shift: int = 5,
    alpha: float = 0.05,
    ridge_alpha: float = 1.0,
    cost_scenarios_bps: Sequence[float] = (0.0, 5.0, 10.0, 20.0),
    redundancy_threshold: float = 0.90,
    latency_lags_observations: Sequence[int] = (0, 1, 5),
) -> dict[str, Any]:
    """Evaluate every declared feature/horizon and adjust one frozen Holm family.

    A negative-control copy shifts each feature forward by the declared number
    of observations. It is intentionally noncausal and never participates in
    feature eligibility. Verified development decisions require the actual
    validated dataset contract for every horizon; caller booleans cannot open
    the PIT or holdout gates.
    """
    if not isinstance(family_id, str) or not family_id.strip():
        raise ValueError("family_id must be non-empty and frozen before screening")
    if mode not in {"engineering_demo", "verified_development"}:
        raise ValueError("mode must be engineering_demo or verified_development")
    if (
        features.empty
        or features.columns.has_duplicates
        or not features.index.is_unique
    ):
        raise ValueError("features must be non-empty with unique rows and columns")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("all candidate feature columns must be numeric")
    horizons = sorted(targets)
    if not horizons or set(horizons) != set(label_end_times):
        raise ValueError(
            "targets and label_end_times must declare the same non-empty horizons"
        )
    if negative_control_shift < 1:
        raise ValueError("negative_control_shift must be at least one observation")
    if not 0 < alpha < 1 or ridge_alpha < 0:
        raise ValueError("alpha must be in (0, 1) and ridge_alpha must be non-negative")
    if not 0 < min_train_fraction < 1:
        raise ValueError("min_train_fraction must be between zero and one")
    if not cost_scenarios_bps or any(
        not np.isfinite(value) or value < 0 for value in cost_scenarios_bps
    ):
        raise ValueError(
            "cost_scenarios_bps must contain finite non-negative assumptions"
        )
    if not 0 < redundancy_threshold <= 1:
        raise ValueError("redundancy_threshold must be in (0, 1]")
    if not latency_lags_observations or any(
        isinstance(lag, bool) or not isinstance(lag, int) or lag < 0
        for lag in latency_lags_observations
    ):
        raise ValueError(
            "latency_lags_observations must contain non-negative integer lags"
        )
    if 0 not in latency_lags_observations:
        raise ValueError(
            "latency_lags_observations must include zero as the reference scenario"
        )

    readiness_by_horizon: dict[int, dict[str, Any]] = {}
    if mode == "verified_development" and validated_dataset_dirs is not None:
        if set(validated_dataset_dirs) != set(horizons):
            raise ValueError(
                "validated_dataset_dirs must provide one validated contract per horizon"
            )
        for horizon in horizons:
            verified_x, verified_y, verified_metadata, verified_contract = load_dataset(
                validated_dataset_dirs[horizon], mode="validated"
            )
            if list(verified_x.columns) != list(features.columns) or not np.allclose(
                verified_x.to_numpy(dtype=float),
                features.to_numpy(dtype=float),
                equal_nan=True,
            ):
                raise PermissionError(
                    f"screening features do not match validated dataset for horizon {horizon}"
                )
            if not np.allclose(
                verified_y.to_numpy(dtype=float),
                targets[horizon].to_numpy(dtype=float),
                equal_nan=True,
            ):
                raise PermissionError(
                    f"screening target does not match validated dataset for horizon {horizon}"
                )
            if not {"decision_time", "target_end_time"}.issubset(
                verified_metadata.columns
            ):
                raise PermissionError(
                    "validated screening dataset lacks decision/target timing metadata"
                )
            supplied_decisions = pd.DatetimeIndex(
                pd.to_datetime(list(decision_times), utc=True, errors="coerce")
            )
            frozen_decisions = pd.DatetimeIndex(
                pd.to_datetime(
                    verified_metadata["decision_time"], utc=True, errors="coerce"
                )
            )
            supplied_ends = pd.DatetimeIndex(
                pd.to_datetime(
                    list(label_end_times[horizon]), utc=True, errors="coerce"
                )
            )
            frozen_ends = pd.DatetimeIndex(
                pd.to_datetime(
                    verified_metadata["target_end_time"], utc=True, errors="coerce"
                )
            )
            if not supplied_decisions.equals(
                frozen_decisions
            ) or not supplied_ends.equals(frozen_ends):
                raise PermissionError(
                    f"screening timestamps do not match validated dataset for horizon {horizon}"
                )
            readiness_by_horizon[horizon] = verified_contract.get("readiness", {})

    n_rows, n_features = features.shape
    expected = n_features * len(horizons)
    persistence_feature = "log_return_1" if "log_return_1" in features else None
    persistence_values_all = (
        pd.to_numeric(features[persistence_feature], errors="coerce").to_numpy(
            dtype=float
        )
        if persistence_feature
        else None
    )
    baselines_by_horizon = {
        horizon: ["zero_return", "training_mean"]
        + (["persistence_log_return_1"] if horizon == 1 and persistence_feature else [])
        for horizon in horizons
    }
    benchmark_hypotheses = sum(
        n_features * len(names) for names in baselines_by_horizon.values()
    )
    baseline_family_id = f"{family_id}:naive-baseline-comparisons-v1"
    trials: list[dict[str, Any]] = []
    p_values: list[float] = []
    redundancy_records: list[dict[str, Any]] = []
    for horizon in horizons:
        target = targets[horizon]
        if (
            not target.index.equals(features.index)
            or len(label_end_times[horizon]) != n_rows
        ):
            raise ValueError(
                f"target and label-end rows must align exactly for horizon {horizon}"
            )
        min_train = max(2, int(n_rows * min_train_fraction))
        folds = create_purged_walk_forward_splits(
            decision_times,
            label_end_times[horizon],
            n_splits=n_splits,
            min_train_size=min_train,
            embargo_observations=embargo_observations,
        )
        for fold in folds:
            corr = features.iloc[list(fold.train_indices)].corr(min_periods=20)
            for left_index, left in enumerate(corr.columns):
                for right in corr.columns[left_index + 1 :]:
                    value = corr.loc[left, right]
                    if pd.notna(value) and abs(float(value)) >= redundancy_threshold:
                        redundancy_records.append(
                            {
                                "horizon": int(horizon),
                                "fold": fold.fold,
                                "feature_a": str(left),
                                "feature_b": str(right),
                                "training_correlation": float(value),
                                "training_rows": len(fold.train_indices),
                                "threshold": redundancy_threshold,
                            }
                        )
        y = pd.to_numeric(target, errors="coerce").to_numpy(dtype=float)
        for feature_id in features.columns:
            x = pd.to_numeric(features[feature_id], errors="coerce").to_numpy(
                dtype=float
            )
            paired_differences: list[float] = []
            benchmark_differences: dict[str, list[float]] = {
                name: [] for name in baselines_by_horizon[horizon]
            }
            benchmark_fold_effects: dict[str, list[float]] = {
                name: [] for name in baselines_by_horizon[horizon]
            }
            fold_effects: list[float] = []
            fold_counts: list[dict[str, int]] = []
            negative_control_differences: list[float] = []
            paper_scenarios: list[dict[str, Any]] = []
            latency_differences: dict[int, list[float]] = {
                lag: [] for lag in latency_lags_observations
            }
            for fold in folds:
                train = np.asarray(fold.train_indices, dtype=int)
                validation = np.asarray(fold.validation_indices, dtype=int)
                train_valid = np.isfinite(x[train]) & np.isfinite(y[train])
                eval_valid = np.isfinite(x[validation]) & np.isfinite(y[validation])
                train = train[train_valid]
                valid = validation[eval_valid]
                if len(train) < 2 or len(valid) < 1:
                    fold_counts.append(
                        {
                            "fold": fold.fold,
                            "train_rows": len(train),
                            "validation_rows": len(valid),
                        }
                    )
                    continue
                prediction = _fit_univariate_ridge(
                    x[train], y[train], x[valid], ridge_alpha
                )
                naive = float(np.mean(y[train]))
                improvement = np.square(y[valid] - naive) - np.square(
                    y[valid] - prediction
                )
                paired_differences.extend(improvement.tolist())
                fold_effects.append(float(np.mean(improvement)))
                benchmark_predictions = {
                    "zero_return": np.zeros(len(valid), dtype=float),
                    "training_mean": np.full(len(valid), naive, dtype=float),
                }
                if horizon == 1 and persistence_feature is not None:
                    persistence_values = persistence_values_all[valid]
                    persistence_mask = np.isfinite(persistence_values)
                else:
                    persistence_values = np.array([], dtype=float)
                    persistence_mask = np.array([], dtype=bool)
                for baseline_name in baselines_by_horizon[horizon]:
                    if baseline_name == "persistence_log_return_1":
                        baseline_mask = persistence_mask
                        baseline_prediction = persistence_values
                    else:
                        baseline_mask = np.ones(len(valid), dtype=bool)
                        baseline_prediction = benchmark_predictions[baseline_name]
                    if baseline_mask.any():
                        baseline_improvement = np.square(
                            y[valid][baseline_mask] - baseline_prediction[baseline_mask]
                        ) - np.square(
                            y[valid][baseline_mask] - prediction[baseline_mask]
                        )
                        benchmark_differences[baseline_name].extend(
                            baseline_improvement.tolist()
                        )
                        benchmark_fold_effects[baseline_name].append(
                            float(np.mean(baseline_improvement))
                        )
                portfolio = _nonoverlapping_paper_portfolio(
                    prediction,
                    y[valid],
                    pd.to_datetime(pd.Series(decision_times), utc=True).iloc[valid],
                    pd.to_datetime(pd.Series(label_end_times[horizon]), utc=True).iloc[
                        valid
                    ],
                )
                for cost_bps in cost_scenarios_bps:
                    paper_scenarios.append(
                        {
                            "fold": fold.fold,
                            "cost_bps_per_turnover_unit": float(cost_bps),
                            "gross_mean_return": float(
                                portfolio["gross_return_sum"] / len(valid)
                            ),
                            "turnover_units": float(portfolio["turnover_units"]),
                            "net_mean_return": float(
                                (
                                    portfolio["gross_return_sum"]
                                    - float(portfolio["turnover_units"])
                                    * float(cost_bps)
                                    / 10000.0
                                )
                                / len(valid)
                            ),
                            "trade_count": int(portfolio["trade_count"]),
                            "skipped_overlapping_signals": int(
                                portfolio["skipped_overlapping_signals"]
                            ),
                            "time_in_market_fraction_approximation": float(
                                portfolio["time_in_market_fraction"]
                            ),
                            "validation_rows": len(valid),
                        }
                    )

                # Future-shifted placebo is reported separately and never used
                # in selection, fitting, or the Holm hypothesis family.
                control_train_positions = train + negative_control_shift
                control_validation_positions = valid + negative_control_shift
                control_train_mask = (control_train_positions < n_rows) & np.isfinite(
                    y[train]
                )
                control_train_mask &= np.isfinite(
                    x[np.minimum(control_train_positions, n_rows - 1)]
                )
                control_validation_mask = control_validation_positions < n_rows
                control_train_x = x[control_train_positions[control_train_mask]]
                control_train_y = y[train[control_train_mask]]
                control_validation_x = x[
                    control_validation_positions[control_validation_mask]
                ]
                control_validation_y = y[valid[control_validation_mask]]
                valid_control = np.isfinite(control_validation_x) & np.isfinite(
                    control_validation_y
                )
                if len(control_train_x) >= 2 and valid_control.any():
                    control_prediction = _fit_univariate_ridge(
                        control_train_x,
                        control_train_y,
                        control_validation_x[valid_control],
                        ridge_alpha,
                    )
                    control_naive = np.full(int(valid_control.sum()), naive)
                    negative_control_differences.extend(
                        (
                            np.square(
                                control_validation_y[valid_control] - control_naive
                            )
                            - np.square(
                                control_validation_y[valid_control] - control_prediction
                            )
                        ).tolist()
                    )
                fold_counts.append(
                    {
                        "fold": fold.fold,
                        "train_rows": len(train),
                        "validation_rows": len(valid),
                    }
                )

                # Availability-delay sensitivity uses only the feature value
                # known lag observations before each decision. This models
                # observation latency, not real vendor/network latency.
                for lag in latency_lags_observations:
                    if lag == 0:
                        delayed_x = x
                    else:
                        delayed_x = np.full(n_rows, np.nan)
                        delayed_x[lag:] = x[:-lag]
                    fold_train_indices = np.asarray(fold.train_indices, dtype=int)
                    fold_validation_indices = np.asarray(
                        fold.validation_indices, dtype=int
                    )
                    lag_train_mask = np.isfinite(
                        delayed_x[fold_train_indices]
                    ) & np.isfinite(y[fold_train_indices])
                    lag_valid_mask = np.isfinite(
                        delayed_x[fold_validation_indices]
                    ) & np.isfinite(y[fold_validation_indices])
                    lag_train = fold_train_indices[lag_train_mask]
                    lag_valid = fold_validation_indices[lag_valid_mask]
                    if len(lag_train) < 2 or not len(lag_valid):
                        continue
                    lag_prediction = _fit_univariate_ridge(
                        delayed_x[lag_train],
                        y[lag_train],
                        delayed_x[lag_valid],
                        ridge_alpha,
                    )
                    lag_naive = float(np.mean(y[lag_train]))
                    latency_differences[lag].extend(
                        (
                            np.square(y[lag_valid] - lag_naive)
                            - np.square(y[lag_valid] - lag_prediction)
                        ).tolist()
                    )

            hac_lag = max(horizon - 1, 5)
            effect, standard_error, p_value, interval = _hac_mean(
                paired_differences, max_lag=hac_lag
            )
            benchmark_reports: dict[str, dict[str, Any]] = {}
            for benchmark_name, differences in benchmark_differences.items():
                bench_effect, bench_se, bench_p, bench_interval = _hac_mean(
                    differences, max_lag=hac_lag
                )
                benchmark_reports[benchmark_name] = {
                    "n_oos_observations": len(differences),
                    "mean_squared_error_improvement_vs_baseline": bench_effect,
                    "hac_standard_error": bench_se if np.isfinite(bench_se) else None,
                    "hac_95pct_interval": bench_interval,
                    "p_value": bench_p,
                    "folds_with_positive_improvement": sum(
                        value > 0 for value in benchmark_fold_effects[benchmark_name]
                    ),
                    "folds_evaluated": len(benchmark_fold_effects[benchmark_name]),
                    "interpretation": "Positive improvement favors the candidate-feature model.",
                }
            control_effect = (
                float(np.mean(negative_control_differences))
                if negative_control_differences
                else None
            )
            latency_reports = []
            for lag, differences in latency_differences.items():
                lag_effect, lag_se, _, lag_interval = _hac_mean(
                    differences, max_lag=max(horizon - 1, 5)
                )
                latency_reports.append(
                    {
                        "delay_observations": lag,
                        "n_oos_observations": len(differences),
                        "mean_squared_error_improvement_vs_training_mean": lag_effect,
                        "hac_standard_error": lag_se if np.isfinite(lag_se) else None,
                        "hac_95pct_interval": lag_interval,
                    }
                )
            coverage = float(np.isfinite(x).sum() / n_rows)
            effect_std = (
                float(np.std(fold_effects, ddof=1)) if len(fold_effects) > 1 else None
            )
            trial = {
                "family_id": family_id,
                "feature_id": str(feature_id),
                "horizon": int(horizon),
                "n_hypotheses_frozen": expected,
                "n_oos_observations": len(paired_differences),
                "coverage": coverage,
                "missing_fraction": 1.0 - coverage,
                "mean_squared_error_improvement_vs_training_mean": effect,
                "hac_standard_error": standard_error
                if np.isfinite(standard_error)
                else None,
                "hac_95pct_interval": interval,
                "p_value": p_value,
                "hac_max_lag": hac_lag,
                "naive_baseline_comparisons": benchmark_reports,
                "baseline_family_id": baseline_family_id,
                "n_baseline_hypotheses_frozen": benchmark_hypotheses,
                "folds_with_positive_improvement": sum(
                    value > 0 for value in fold_effects
                ),
                "fold_count_evaluated": len(fold_effects),
                "fold_row_counts": fold_counts,
                "fold_effect_std": effect_std,
                "fold_effect_min": float(min(fold_effects)) if fold_effects else None,
                "fold_effect_max": float(max(fold_effects)) if fold_effects else None,
                "paper_portfolio_scenarios": paper_scenarios,
                "paper_portfolio_warning": "Illustrative single-unit sequential positions; active target overlaps are skipped, while execution timing, capacity, funding, spread, and slippage are not modeled.",
                "latency_robustness": latency_reports,
                "latency_robustness_warning": "Delays are native-observation shifts, not measured vendor/network latency.",
                "future_shift_negative_control_mean_improvement": control_effect,
                "negative_control_shift_observations": negative_control_shift,
                "negative_control_is_noncausal_and_not_selected": True,
                "correction": "Holm across all features x declared horizons in family",
            }
            trials.append(trial)
            p_values.append(p_value)

    adjusted = holm_adjust(p_values)
    benchmark_tests = [
        (trial_index, name, report["p_value"])
        for trial_index, trial in enumerate(trials)
        for name, report in trial["naive_baseline_comparisons"].items()
        if report["n_oos_observations"] >= 20
    ]
    benchmark_adjusted = holm_adjust([item[2] for item in benchmark_tests])
    for (trial_index, name, _), adjusted_p in zip(benchmark_tests, benchmark_adjusted):
        trials[trial_index]["naive_baseline_comparisons"][name][
            "holm_adjusted_p_value"
        ] = adjusted_p
    for trial, adjusted_p in zip(trials, adjusted):
        trial["holm_adjusted_p_value"] = adjusted_p
        decision, reason = _feature_decision(
            trial,
            mode=mode,
            readiness=readiness_by_horizon.get(trial["horizon"], {}),
            alpha=alpha,
        )
        trial["decision"] = decision
        trial["decision_reason"] = reason

    pair_counts = Counter(
        (item["feature_a"], item["feature_b"]) for item in redundancy_records
    )
    redundancy_summary = [
        {
            "feature_a": pair[0],
            "feature_b": pair[1],
            "fold_horizon_occurrences": count,
            "records": [
                item
                for item in redundancy_records
                if (item["feature_a"], item["feature_b"]) == pair
            ],
        }
        for pair, count in sorted(pair_counts.items())
    ]
    return {
        "schema_version": "1.0.0",
        "family_id": family_id,
        "mode": mode,
        "readiness_linked": bool(readiness_by_horizon),
        "horizons": horizons,
        "feature_ids": [str(column) for column in features.columns],
        "n_hypotheses_frozen": expected,
        "correction": "Holm step-down",
        "hypothesis_families": [
            {
                "family_id": family_id,
                "hypothesis_count": expected,
                "comparison": "feature model versus training-mean forecast for each feature and horizon",
            },
            {
                "family_id": baseline_family_id,
                "hypothesis_count": benchmark_hypotheses,
                "comparison": "feature model versus each available naive baseline for each feature and horizon",
                "baselines_by_horizon": {
                    str(horizon): names
                    for horizon, names in baselines_by_horizon.items()
                },
                "correction": "Holm step-down across all available baseline comparisons",
            },
        ],
        "n_baseline_hypotheses_frozen": benchmark_hypotheses,
        "baseline_correction": "Holm across all feature x horizon x available naive-baseline comparisons",
        "alpha": alpha,
        "split_method": "expanding chronological with label-overlap purge and explicit embargo",
        "cost_scenarios_bps_per_turnover_unit": [
            float(value) for value in cost_scenarios_bps
        ],
        "latency_lags_observations": list(latency_lags_observations),
        "redundancy_threshold": redundancy_threshold,
        "training_fold_redundancy_pairs": redundancy_summary,
        "training_fold_redundancy_records": redundancy_records,
        "trials": trials,
        "warnings": [
            "Screening does not authenticate source clocks.",
            "Negative controls are diagnostics and do not enter candidate selection.",
            "No trial result is a trading-performance claim.",
        ],
    }
