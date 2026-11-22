"""Evaluation and chronological holdout scoring for local-file EDA."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quant.eda.volatility import (
    _garch_volatility_walk_forward,
    _hac_mean_test,
    _holm_adjust,
    _safe_float,
    _volatility_regime_metrics,
)


def _highly_correlated_pairs(
    training_rows: pd.DataFrame, feature_names: list[str], threshold: float = 0.90
) -> list[dict[str, Any]]:
    """Report redundant candidate pairs using training rows only."""
    if len(feature_names) < 2 or len(training_rows) < 3:
        return []
    correlation = training_rows[feature_names].corr(min_periods=3)
    pairs = []
    for left_index, left in enumerate(feature_names):
        for right in feature_names[left_index + 1 :]:
            value = correlation.loc[left, right]
            if pd.notna(value) and abs(value) >= threshold:
                pairs.append(
                    {
                        "feature_a": left,
                        "feature_b": right,
                        "training_correlation": float(value),
                        "absolute_correlation_threshold": threshold,
                    }
                )
    return pairs


def _cost_sensitivity(
    actual: np.ndarray,
    prediction: np.ndarray,
    cost_bps: tuple[float, ...] = (0, 1, 5, 10, 20),
    segments: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Illustrative sign-position turnover scenarios; not executable P&L."""
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if len(actual) != len(prediction) or len(actual) == 0:
        return {
            "status": "skipped",
            "reason": "actual and prediction arrays must be non-empty and aligned",
        }
    segments = segments or [(actual, prediction)]
    gross_parts = []
    turnover_parts = []
    for segment_actual, segment_prediction in segments:
        segment_actual = np.asarray(segment_actual, dtype=float)
        segment_prediction = np.asarray(segment_prediction, dtype=float)
        if len(segment_actual) != len(segment_prediction) or len(segment_actual) == 0:
            return {
                "status": "skipped",
                "reason": "each cost sensitivity segment must contain aligned observations",
            }
        positions = np.sign(segment_prediction)
        turnover_parts.append(np.abs(np.diff(np.r_[0.0, positions])))
        gross_parts.append(segment_actual * 10_000.0 * positions)
    gross_bps = np.concatenate(gross_parts)
    turnover = np.concatenate(turnover_parts)
    total_turnover = float(turnover.sum())
    scenarios = []
    for cost in cost_bps:
        net_bps = gross_bps - turnover * cost
        scenarios.append(
            {
                "assumed_cost_bps_per_unit_turnover": float(cost),
                "gross_return_bps_per_observation": float(gross_bps.mean()),
                "net_return_bps_per_observation": float(net_bps.mean()),
                "cumulative_net_return_bps": float(net_bps.sum()),
                "total_turnover_units": total_turnover,
                "turnover_units_per_observation": total_turnover / len(turnover),
                "observations": int(len(actual)),
            }
        )
    return {
        "status": "illustrative_only",
        "position_rule": "sign of one-feature linear forecast; -1 short, 0 flat, +1 long",
        "turnover_rule": "absolute position change, including initial transition from flat at each segment boundary",
        "return_proxy": "close-to-close research label converted to basis points; no executable fill model",
        "scenarios": scenarios,
    }


def _evaluation_partitions(
    frame: pd.DataFrame, evaluation: dict[str, Any]
) -> pd.Series:
    """Tag table rows with the evaluation role used by the chronological screen."""
    labels = pd.Series("warmup_purged_or_unscored", index=frame.index, dtype="object")
    if evaluation.get("status") != "completed":
        labels[:] = "not_evaluated"
        return labels
    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    split = evaluation["split"]
    first_validation = pd.to_datetime(split["validation_start"], utc=True)
    diagnostic_start = pd.to_datetime(split["diagnostic_start"], utc=True)
    labels.loc[timestamps < first_validation] = "development_training"
    for fold in evaluation["folds"]:
        start = pd.to_datetime(fold["validation_start"], utc=True)
        end = pd.to_datetime(fold["validation_end"], utc=True)
        labels.loc[timestamps.between(start, end)] = f"validation_fold_{fold['fold']}"
    labels.loc[timestamps >= diagnostic_start] = (
        "previously_inspected_diagnostic_segment"
    )
    return labels


def _evaluate(
    frame: pd.DataFrame, horizon: int, feature_names: list[str]
) -> dict[str, Any]:
    """Expanding walk-forward validation followed by a chronological final segment."""
    target = f"future_log_return_{horizon}"
    rows = frame.dropna(subset=feature_names + [target]).reset_index(drop=True)
    if len(rows) < 30:
        return {
            "status": "skipped",
            "reason": "fewer than 30 complete feature/label rows",
        }
    n = len(rows)
    initial_train_end, diagnostic_start = int(n * 0.6), int(n * 0.8)
    diagnostic = rows.iloc[diagnostic_start:]
    validation_blocks = [
        block
        for block in np.array_split(np.arange(initial_train_end, diagnostic_start), 3)
        if len(block)
    ]
    folds = []
    fold_purge_stats = []
    for block_index, block in enumerate(validation_blocks):
        start, end = int(block[0]), int(block[-1] + 1)
        raw_train = rows.iloc[:start]
        validation = rows.iloc[start:end]
        # Purge by actual target intervals: complete-case rows can be non-consecutive.
        validation_label_start = validation["label_start"].min()
        train = raw_train.loc[raw_train["label_end"] < validation_label_start]
        next_start_index = (
            int(validation_blocks[block_index + 1][0])
            if block_index + 1 < len(validation_blocks)
            else diagnostic_start
        )
        next_label_start = rows.iloc[next_start_index]["label_start"]
        raw_validation_count = len(validation)
        validation = validation.loc[validation["label_end"] < next_label_start]
        if train.empty or validation.empty:
            continue
        folds.append((train, validation))
        fold_purge_stats.append(
            {
                "purged_training_rows": int(len(raw_train) - len(train)),
                "purged_validation_rows": int(raw_validation_count - len(validation)),
            }
        )
    final_train = rows.iloc[:diagnostic_start]
    final_train = final_train.loc[
        final_train["label_end"] < diagnostic["label_start"].min()
    ]
    if not folds or final_train.empty or diagnostic.empty:
        return {
            "status": "skipped",
            "reason": "insufficient rows after expanding folds and overlap purging",
        }

    def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
        return float(np.sqrt(np.mean((actual - predicted) ** 2)))

    validation_actual = np.concatenate(
        [valid[target].to_numpy(dtype=float) for _, valid in folds]
    )
    validation_baseline = np.concatenate(
        [np.full(len(valid), float(train[target].mean())) for train, valid in folds]
    )
    final_baseline_mean = float(final_train[target].mean())
    diagnostic_actual = diagnostic[target].to_numpy(dtype=float)
    no_change_validation_rmse = rmse(
        validation_actual, np.zeros(len(validation_actual))
    )
    no_change_train_rmse = rmse(
        final_train[target].to_numpy(), np.zeros(len(final_train))
    )
    no_change_diagnostic_rmse = rmse(diagnostic_actual, np.zeros(len(diagnostic)))
    result: dict[str, Any] = {
        "status": "completed",
        "target": target,
        "target_definition": f"log(close[t+{horizon}] / close[t]); origin at close[t], label starts at next observation",
        "label_interpretation": "Close-to-close research label; attainable execution prices and trading returns are not modeled.",
        "execution_timing_assumption": {
            "signal_origin": "current observation close at t",
            "label_interval": f"(t, t+{horizon}] native observations",
            "execution_delay": "not modeled",
            "limitation": "The close at t may not be attainable after feature calculation; no next-open/next-bar fill series is available, so this target is not executable P&L.",
        },
        "split": {
            "method": "three expanding chronological validation folds with label-interval purging; final chronological segment excluded from ranking",
            "train_rows_final_fit": int(len(final_train)),
            "validation_rows_total": int(len(validation_actual)),
            "diagnostic_rows": int(len(diagnostic)),
            "train_end": final_train["timestamp"].iloc[-1].isoformat(),
            "validation_start": folds[0][1]["timestamp"].iloc[0].isoformat(),
            "validation_end": folds[-1][1]["timestamp"].iloc[-1].isoformat(),
            "diagnostic_start": diagnostic["timestamp"].iloc[0].isoformat(),
            "last_validation_label_end": folds[-1][1]["label_end"].max().isoformat(),
            "first_diagnostic_label_start": diagnostic["label_start"].min().isoformat(),
        },
        "purge_observations": horizon,
        "purging": {
            "method": "remove rows unless label_end < next split label_start",
            "nominal_horizon_observations": horizon,
            "note": "purged row count is data-dependent when complete-case feature rows are non-consecutive",
        },
        "folds": [
            {
                "fold": index + 1,
                "train_rows": int(len(train)),
                "validation_rows": int(len(valid)),
                "train_end": train["timestamp"].iloc[-1].isoformat(),
                "train_label_end": train["label_end"].max().isoformat(),
                "validation_start": valid["timestamp"].iloc[0].isoformat(),
                "validation_label_start": valid["label_start"].min().isoformat(),
                "validation_end": valid["timestamp"].iloc[-1].isoformat(),
                "validation_label_end": valid["label_end"].max().isoformat(),
                "training_feature_redundancy": _highly_correlated_pairs(
                    train, feature_names
                ),
                **fold_purge_stats[index],
            }
            for index, (train, valid) in enumerate(folds)
        ],
        "baseline": {
            "type": "training mean return, refit at each fold",
            "validation_rmse": rmse(validation_actual, validation_baseline),
            "train_rmse": rmse(
                final_train[target].to_numpy(),
                np.full(len(final_train), final_baseline_mean),
            ),
            "diagnostic_rmse": rmse(
                diagnostic_actual, np.full(len(diagnostic), final_baseline_mean)
            ),
        },
        "no_change_baseline": {
            "type": "zero forward return",
            "validation_rmse": no_change_validation_rmse,
            "train_rmse": no_change_train_rmse,
            "diagnostic_rmse": no_change_diagnostic_rmse,
        },
        "ranking_basis": "pooled expanding walk-forward validation RMSE improvement over fold-specific training-mean baseline; final segment is not used for ranking",
        "validation_loss_test": "two-sided normal approximation HAC test of the mean paired squared-error improvement",
        "cost_sensitivity_assumptions": {
            "cost_grid_bps_per_unit_turnover": [0, 1, 5, 10, 20],
            "position_rule": "sign of the fitted univariate forecast; -1/0/+1",
            "limitation": "Illustrative turnover and cost scenarios only; feed units, spread, slippage, funding, fills, and execution times are unavailable.",
            "overlapping_label_warning": "For horizon > 1, adjacent close-to-close labels overlap; summing per-observation returns is not portfolio P&L and may double-count exposure.",
        },
        "features": [],
        "limitations": [
            "the final segment was previously inspected in project EDA and is not a genuinely untouched holdout",
            "cost scenarios use assumed basis-point costs and close-to-close labels, not realized execution returns",
            "for horizons greater than one, labels overlap and summed cost scenarios can double-count exposure; they are not portfolio P&L",
            "predictive results are descriptive and not PIT-certified",
        ],
    }
    for name in feature_names:
        valid_predictions = []
        fold_feature_rows = []
        failed = None
        for train, valid in folds:
            x_train = train[name].to_numpy(dtype=float)
            x_valid = valid[name].to_numpy(dtype=float)
            x_mean, x_std = float(x_train.mean()), float(x_train.std())
            if x_std == 0 or not np.isfinite(x_std):
                failed = "constant in at least one fold training split"
                break
            design = np.column_stack(
                [np.ones(len(x_train)), (x_train - x_mean) / x_std]
            )
            coefficients = np.linalg.lstsq(
                design, train[target].to_numpy(dtype=float), rcond=None
            )[0]
            prediction = (
                coefficients[0] + ((x_valid - x_mean) / x_std) * coefficients[1]
            )
            valid_predictions.append(prediction)
            valid_actual = valid[target].to_numpy(dtype=float)
            baseline_prediction = np.full(len(valid), float(train[target].mean()))
            baseline_fold_rmse = rmse(valid_actual, baseline_prediction)
            feature_fold_rmse = rmse(valid[target].to_numpy(), prediction)
            fold_feature_rows.append(
                {
                    "train_rows": int(len(train)),
                    "validation_rows": int(len(valid)),
                    "validation_rmse": feature_fold_rmse,
                    "baseline_rmse": baseline_fold_rmse,
                    "improvement_vs_baseline": baseline_fold_rmse - feature_fold_rmse,
                    "volatility_regime_metrics": _volatility_regime_metrics(
                        train, valid, valid_actual, prediction, baseline_prediction
                    ),
                }
            )
        if failed:
            result["features"].append(
                {"feature": name, "status": "skipped", "reason": failed}
            )
            continue
        x_train = final_train[name].to_numpy(dtype=float)
        x_diagnostic = diagnostic[name].to_numpy(dtype=float)
        x_mean, x_std = float(x_train.mean()), float(x_train.std())
        if x_std == 0 or not np.isfinite(x_std):
            result["features"].append(
                {
                    "feature": name,
                    "status": "skipped",
                    "reason": "constant in final training split",
                }
            )
            continue
        final_design = np.column_stack(
            [np.ones(len(x_train)), (x_train - x_mean) / x_std]
        )
        final_coefficients = np.linalg.lstsq(
            final_design, final_train[target].to_numpy(dtype=float), rcond=None
        )[0]
        diagnostic_prediction = (
            final_coefficients[0]
            + ((x_diagnostic - x_mean) / x_std) * final_coefficients[1]
        )
        pooled_validation_prediction = np.concatenate(valid_predictions)
        validation_rmse = rmse(validation_actual, pooled_validation_prediction)
        train_rmse = rmse(
            final_train[target].to_numpy(), final_design @ final_coefficients
        )
        diagnostic_rmse = rmse(diagnostic_actual, diagnostic_prediction)
        loss_improvement = (validation_actual - validation_baseline) ** 2 - (
            validation_actual - pooled_validation_prediction
        ) ** 2
        regime_states = {}
        for state in ("low_or_normal", "high_volatility"):
            state_folds = [
                fold["volatility_regime_metrics"]["states"][state]
                for fold in fold_feature_rows
                if fold.get("volatility_regime_metrics", {}).get("status")
                == "completed"
                and fold["volatility_regime_metrics"]["states"][state][
                    "validation_rows"
                ]
                > 0
            ]
            observations = sum(item["validation_rows"] for item in state_folds)
            regime_states[state] = {
                "folds_with_observations": len(state_folds),
                "validation_rows": observations,
                "weighted_improvement_vs_baseline": (
                    sum(
                        item["improvement_vs_baseline"] * item["validation_rows"]
                        for item in state_folds
                    )
                    / observations
                    if observations
                    else None
                ),
                "folds_with_positive_improvement": sum(
                    item["improvement_vs_baseline"] > 0 for item in state_folds
                ),
            }
        validation_segments = [
            (valid[target].to_numpy(dtype=float), prediction)
            for (_, valid), prediction in zip(folds, valid_predictions)
        ]
        validation_cost_sensitivity = _cost_sensitivity(
            validation_actual,
            pooled_validation_prediction,
            segments=validation_segments,
        )
        diagnostic_cost_sensitivity = _cost_sensitivity(
            diagnostic_actual, diagnostic_prediction
        )
        hac_lags = min(20, max(horizon, int(len(loss_improvement) ** 0.25)))
        hac_statistic, hac_p_value = _hac_mean_test(loss_improvement, hac_lags)
        result["features"].append(
            {
                "feature": name,
                "status": "completed",
                "train_rmse": train_rmse,
                "validation_rmse": validation_rmse,
                "validation_improvement_vs_baseline": result["baseline"][
                    "validation_rmse"
                ]
                - validation_rmse,
                "validation_improvement_vs_no_change": no_change_validation_rmse
                - validation_rmse,
                "diagnostic_rmse": diagnostic_rmse,
                "folds": fold_feature_rows,
                "volatility_regime_stability": {
                    "state_definition": "per-fold training-only 75th percentile of prior volatility_20",
                    "states": regime_states,
                    "interpretation": "descriptive validation stability; low/high state membership uses lagged volatility only",
                },
                "cost_sensitivity": {
                    "validation": validation_cost_sensitivity,
                    "previously_inspected_diagnostic_segment": diagnostic_cost_sensitivity,
                },
                "folds_with_positive_improvement": sum(
                    row["improvement_vs_baseline"] > 0 for row in fold_feature_rows
                ),
                "fold_count": len(fold_feature_rows),
                "validation_mean_squared_error_improvement": _safe_float(
                    loss_improvement.mean()
                ),
                "validation_hac_lags": hac_lags,
                "validation_loss_hac_statistic": _safe_float(hac_statistic),
                "validation_loss_p_value": _safe_float(hac_p_value),
                "validation_loss_p_value_holm": None,
            }
        )
    result["features"].sort(
        key=lambda item: item.get("validation_improvement_vs_baseline", -np.inf),
        reverse=True,
    )
    _holm_adjust(result["features"])
    effective_p_count = sum(
        item.get("validation_loss_p_value") is not None for item in result["features"]
    )
    result["multiple_testing"] = {
        "adjustment": "Holm-Bonferroni step-down",
        "family_scope": "all candidate feature hypotheses supplied to this one _evaluate call at the configured target and horizon",
        "candidate_hypothesis_count": len(result["features"]),
        "reported_raw_p_value_count": effective_p_count,
        "unavailable_p_values_counted_as_one": len(result["features"])
        - effective_p_count,
        "hypotheses": [
            {
                "feature": item["feature"],
                "status": item["status"],
                "raw_p_value": item.get("validation_loss_p_value"),
                "adjustment_input_p_value": item["holm_adjustment_input_p_value"],
                "adjustment_input_status": item["holm_adjustment_input_status"],
                "holm_adjusted_p_value": item.get("validation_loss_p_value_holm"),
            }
            for item in result["features"]
        ],
        "limitations": [
            "prior exploratory runs, alternative horizons/configurations, and hypotheses not passed to this call are outside this family",
            "repeated inspection and researcher degrees of freedom remain; adjusted p-values are exploratory, not confirmatory",
        ],
    }
    result["tested_search_space"] = {
        "target": target,
        "horizon_native_observations": horizon,
        "candidate_features": list(feature_names),
        "candidate_count": len(feature_names),
        "validation_design": "three expanding chronological folds; actual label intervals purged",
        "primary_test": "two-sided HAC test of paired validation squared-error improvement over fold-specific training-mean baseline",
        "baselines": ["fold-specific training mean", "zero return"],
        "cost_scenarios_bps_per_unit_turnover": [0, 1, 5, 10, 20],
        "multiple_testing_adjustment": "Holm-Bonferroni across every candidate listed here; unavailable p-values use 1.0",
        "excluded_source_hypotheses": [],
        "scope_limitation": "per-run and per-horizon family only; historical runs/horizons are not jointly corrected",
    }
    result["multiple_testing_note"] = (
        f"Holm adjustment (Holm-Bonferroni) applied across all {len(result['features'])} declared candidate hypotheses; "
        f"{len(result['features']) - effective_p_count} unavailable p-values counted as 1.0. "
        "Adjustment is per-run/per-horizon only; inference remains exploratory."
    )
    result["garch_volatility_oos"] = _garch_volatility_walk_forward(
        frame, folds, horizon
    )
    return result


def _evaluate_external_holdout(
    development: pd.DataFrame,
    external: pd.DataFrame,
    feature_names: list[str],
    horizon: int,
    embargo_native_observations: int = 0,
) -> dict[str, Any]:
    """Score once; retain label purge and add a native-origin embargo before holdout."""
    if (
        not isinstance(embargo_native_observations, int)
        or isinstance(embargo_native_observations, bool)
        or embargo_native_observations < 0
    ):
        raise ValueError("embargo_native_observations must be a non-negative integer")
    target = f"future_log_return_{horizon}"
    if external.empty:
        return {
            "status": "skipped",
            "reason": "external holdout has no rows",
            "embargo_native_observations": embargo_native_observations,
            "embargoed_native_origin_rows": 0,
        }
    holdout_start = external["timestamp"].min()
    purge_eligible_origins = (
        development.loc[
            (development["timestamp"] < holdout_start)
            & (development["label_end"] < holdout_start),
            "timestamp",
        ]
        .drop_duplicates()
        .sort_values(kind="stable")
    )
    embargoed_origins = (
        set(purge_eligible_origins.tail(embargo_native_observations))
        if embargo_native_observations
        else set()
    )
    actual_embargoed_rows = len(embargoed_origins)
    results = []
    for name in feature_names:
        train = development.dropna(subset=[name, target]).copy()
        train = train.loc[
            (train["label_end"] < holdout_start)
            & ~train["timestamp"].isin(embargoed_origins)
        ]
        test = external.dropna(subset=[name, target]).copy()
        if len(train) < 30 or len(test) < 10:
            results.append(
                {
                    "feature": name,
                    "status": "skipped",
                    "reason": "requires at least 30 development rows and 10 labeled external rows",
                    "development_rows": int(len(train)),
                    "holdout_rows": int(len(test)),
                    "embargoed_native_origin_rows": actual_embargoed_rows,
                }
            )
            continue
        x_train = train[name].to_numpy(dtype=float)
        x_test = test[name].to_numpy(dtype=float)
        x_mean, x_std = float(x_train.mean()), float(x_train.std())
        if x_std == 0 or not np.isfinite(x_std):
            results.append(
                {
                    "feature": name,
                    "status": "skipped",
                    "reason": "constant in development sample",
                    "embargoed_native_origin_rows": actual_embargoed_rows,
                }
            )
            continue
        design = np.column_stack([np.ones(len(x_train)), (x_train - x_mean) / x_std])
        coefficients = np.linalg.lstsq(
            design, train[target].to_numpy(dtype=float), rcond=None
        )[0]
        prediction = coefficients[0] + ((x_test - x_mean) / x_std) * coefficients[1]
        actual = test[target].to_numpy(dtype=float)
        baseline = np.full(len(test), float(train[target].mean()))

        def rmse(predicted: np.ndarray) -> float:
            return float(np.sqrt(np.mean((actual - predicted) ** 2)))

        results.append(
            {
                "feature": name,
                "status": "scored_once_no_selection",
                "development_rows": int(len(train)),
                "holdout_rows": int(len(test)),
                "embargoed_native_origin_rows": actual_embargoed_rows,
                "development_end": train["timestamp"].max().isoformat(),
                "holdout_start": test["timestamp"].min().isoformat(),
                "holdout_end": test["timestamp"].max().isoformat(),
                "model_rmse": rmse(prediction),
                "training_mean_baseline_rmse": rmse(baseline),
                "zero_return_baseline_rmse": rmse(np.zeros(len(test))),
                "cost_sensitivity": _cost_sensitivity(actual, prediction),
            }
        )
    scored = [item for item in results if item["status"] == "scored_once_no_selection"]
    return {
        "status": "completed" if scored else "skipped",
        "purpose": "final diagnostic only; do not use to choose, tune, or reorder features",
        "target": target,
        "holdout_start": holdout_start.isoformat(),
        "embargo_native_observations": embargo_native_observations,
        "embargoed_native_origin_rows": actual_embargoed_rows,
        "features": results,
        "limitation": "A separate input path and later timestamps do not prove that the holdout was never previously inspected.",
    }
