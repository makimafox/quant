"""Paired loss evidence and uncertainty for nested feature selection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.evaluation.metrics import (
    block_bootstrap_mean_ci,
    block_bootstrap_mean_test,
    holm_adjust,
)

BOOTSTRAP_REPLICATES = 300
SEED = 1729


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(predicted) - np.asarray(actual)) ** 2)))


def _paired_error_evidence(predictions: pd.DataFrame) -> pd.DataFrame:
    """Fold-wise metrics with paired moving-block uncertainty versus zero return."""
    rows = []
    for (horizon, model, feature_set, fold), part in predictions.groupby(
        ["horizon", "model", "feature_set", "fold"], sort=False
    ):
        actual = part.actual_return.to_numpy(float)
        predicted = part.predicted_return.to_numpy(float)
        zero_losses = actual**2
        candidate_losses = (predicted - actual) ** 2
        improvement = zero_losses - candidate_losses
        ci = block_bootstrap_mean_ci(
            improvement,
            replicates=BOOTSTRAP_REPLICATES,
            seed=SEED + int(horizon) * 101 + int(part.original_timeline_index.min()),
        )
        test = block_bootstrap_mean_test(
            improvement,
            replicates=BOOTSTRAP_REPLICATES,
            seed=SEED + int(horizon) * 211 + int(part.original_timeline_index.min()),
        )
        rows.append(
            {
                "horizon": int(horizon),
                "model": model,
                "feature_set": feature_set,
                "fold": fold,
                "paired_mse_improvement_vs_zero": float(improvement.mean()),
                "paired_mse_ci_95_low": ci["ci_95_low"],
                "paired_mse_ci_95_high": ci["ci_95_high"],
                "paired_p_value_unadjusted": test["p_value_unadjusted"],
                "dependence_aware_method": ci["method"],
                "block_length": ci["block_length"],
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["paired_p_value_holm"] = np.nan
        for (horizon, model), indexes in frame.groupby(
            ["horizon", "model"]
        ).groups.items():
            frame.loc[indexes, "paired_p_value_holm"] = holm_adjust(
                frame.loc[indexes, "paired_p_value_unadjusted"].fillna(1).tolist()
            )
    return frame


def _feature_importance_stability(importance: pd.DataFrame) -> pd.DataFrame:
    ridge = importance.loc[importance.model.eq("ridge")].copy()
    if ridge.empty:
        return pd.DataFrame()
    records = []
    for (horizon, feature), part in ridge.groupby(["horizon", "feature"]):
        available = part.dropna(subset=["delta_rmse"])
        values = available.delta_rmse.to_numpy(float)
        ranks = available.importance_rank.to_numpy(float)
        p = available.groupby("fold").positive_importance.mean()
        records.append(
            {
                "horizon": int(horizon),
                "feature": feature,
                "feature_group": part.feature_group.iloc[0],
                "mean_importance": float(np.mean(values)) if len(values) else np.nan,
                "median_importance": float(np.median(values))
                if len(values)
                else np.nan,
                "importance_std": float(np.std(values, ddof=1))
                if len(values) > 1
                else 0.0,
                "positive_importance_frequency": float(np.mean(values > 0)),
                "folds_assessed": int(len(values)),
                "mean_rank": float(np.nanmean(ranks)) if len(ranks) else np.nan,
                "rank_std": float(np.nanstd(ranks, ddof=1))
                if np.isfinite(ranks).sum() > 1
                else np.nan,
                "rank_consistency": float(1 / (1 + np.nanstd(ranks, ddof=1)))
                if np.isfinite(ranks).sum() > 1
                else np.nan,
                "fold_positive_frequency_mean": float(p.mean()),
                "research_decision": "INSUFFICIENT_EVIDENCE",
            }
        )
    stable = pd.DataFrame(records)
    # Paired block-bootstrap tests on out-of-fold squared-error deltas, Holm by horizon.
    return stable


def _paired_subset_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if predictions.empty:
        return pd.DataFrame()
    for (horizon, model, fold), part in predictions.groupby(
        ["horizon", "model", "fold"], sort=False
    ):
        full = part.loc[part.feature_set.eq("all_features")].set_index(
            "original_timeline_index"
        )
        if full.empty:
            continue
        for feature_set, candidate in part.groupby("feature_set", sort=False):
            if feature_set == "all_features":
                continue
            current = candidate.set_index("original_timeline_index")
            common = full.index.intersection(current.index)
            if len(common) < 30:
                continue
            delta = (
                (
                    full.loc[common, "predicted_return"]
                    - full.loc[common, "actual_return"]
                )
                ** 2
                - (
                    current.loc[common, "predicted_return"]
                    - current.loc[common, "actual_return"]
                )
                ** 2
            ).to_numpy(float)
            ci = block_bootstrap_mean_ci(
                delta,
                replicates=BOOTSTRAP_REPLICATES,
                seed=SEED + int(horizon) * 31 + len(feature_set) + int(common[0]),
            )
            test = block_bootstrap_mean_test(
                delta,
                replicates=BOOTSTRAP_REPLICATES,
                seed=SEED + int(horizon) * 47 + len(feature_set) + int(common[0]),
            )
            rows.append(
                {
                    "horizon": int(horizon),
                    "model": model,
                    "fold": fold,
                    "feature_set": feature_set,
                    "n_paired": len(common),
                    "paired_mse_improvement_vs_full": float(delta.mean()),
                    "paired_mse_ci_95_low": ci["ci_95_low"],
                    "paired_mse_ci_95_high": ci["ci_95_high"],
                    "p_value_unadjusted": test["p_value_unadjusted"],
                    "same_evaluation_timestamps": True,
                    "dependence_aware_method": ci["method"],
                    "block_length": ci["block_length"],
                }
            )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_value_holm"] = np.nan
        for (horizon, model), indexes in result.groupby(
            ["horizon", "model"]
        ).groups.items():
            result.loc[indexes, "p_value_holm"] = holm_adjust(
                result.loc[indexes, "p_value_unadjusted"].fillna(1).tolist()
            )
    return result


def _paired_oof_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    """Paired OOF loss comparisons pooled over disjoint outer validation blocks."""
    rows = []
    for (horizon, model), part in predictions.groupby(["horizon", "model"], sort=False):
        full = part.loc[part.feature_set.eq("all_features")].set_index(
            "original_timeline_index"
        )
        if full.empty:
            continue
        full = full.sort_index()
        for feature_set, candidate in part.groupby("feature_set", sort=False):
            if feature_set == "all_features":
                continue
            candidate = candidate.set_index("original_timeline_index").sort_index()
            common = full.index.intersection(candidate.index)
            if len(common) < 30:
                continue
            delta = (
                (
                    full.loc[common, "predicted_return"]
                    - full.loc[common, "actual_return"]
                )
                ** 2
                - (
                    candidate.loc[common, "predicted_return"]
                    - candidate.loc[common, "actual_return"]
                )
                ** 2
            ).to_numpy(float)
            ci = block_bootstrap_mean_ci(
                delta,
                replicates=BOOTSTRAP_REPLICATES,
                seed=SEED + int(horizon) * 1301 + len(feature_set),
            )
            test = block_bootstrap_mean_test(
                delta,
                replicates=BOOTSTRAP_REPLICATES,
                seed=SEED + int(horizon) * 1601 + len(feature_set),
            )
            rows.append(
                {
                    "horizon": int(horizon),
                    "model": model,
                    "feature_set": feature_set,
                    "paired_oof_rows": len(common),
                    "folds_assessed": candidate.fold.nunique(),
                    "paired_mse_improvement_vs_full": float(delta.mean()),
                    "paired_mse_ci_95_low": ci["ci_95_low"],
                    "paired_mse_ci_95_high": ci["ci_95_high"],
                    "p_value_unadjusted": test["p_value_unadjusted"],
                    "dependence_aware_method": ci["method"],
                    "block_length": ci["block_length"],
                }
            )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_value_holm"] = np.nan
        for (horizon, model), indexes in result.groupby(
            ["horizon", "model"]
        ).groups.items():
            result.loc[indexes, "p_value_holm"] = holm_adjust(
                result.loc[indexes, "p_value_unadjusted"].fillna(1).tolist()
            )
    return result


def _attach_importance_uncertainty(
    importance: pd.DataFrame,
    cluster_importance: pd.DataFrame,
    point_rows: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if point_rows.empty:
        return importance, cluster_importance
    base_rmse = {}
    for (horizon, model), part in predictions.loc[
        predictions.feature_set.eq("all_features")
    ].groupby(["horizon", "model"]):
        base_rmse[(int(horizon), model)] = _rmse(
            part.actual_return.to_numpy(float), part.predicted_return.to_numpy(float)
        )

    def calculate(table: pd.DataFrame, prefix: str) -> pd.DataFrame:
        if table.empty:
            return table
        table = table.copy()
        for col in (
            "delta_rmse_ci_95_low",
            "delta_rmse_ci_95_high",
            "p_value_unadjusted",
            "p_value_holm",
        ):
            table[col] = np.nan
        for (horizon, model), table_indexes in table.groupby(
            ["horizon", "model"]
        ).groups.items():
            test_rows = []
            p_values = []
            for idx in table_indexes:
                row = table.loc[idx]
                key = (
                    row["feature"]
                    if "feature" in row
                    else "cluster::" + "|".join(sorted(str(row.members).split("|")))
                )
                delta = (
                    point_rows.loc[
                        (point_rows.horizon.eq(horizon))
                        & point_rows.model.eq(model)
                        & point_rows.importance_key.eq(key)
                    ]
                    .sort_values(["fold", "original_timeline_index"])
                    .paired_squared_error_delta.to_numpy(float)
                )
                if len(delta) < 30:
                    p_values.append(1.0)
                    test_rows.append((idx, np.nan, np.nan, np.nan))
                    continue
                ci = block_bootstrap_mean_ci(
                    delta,
                    replicates=BOOTSTRAP_REPLICATES,
                    seed=SEED + int(horizon) * 719 + idx,
                )
                test = block_bootstrap_mean_test(
                    delta,
                    replicates=BOOTSTRAP_REPLICATES,
                    seed=SEED + int(horizon) * 919 + idx,
                )
                baseline = base_rmse.get((int(horizon), model), np.nan)
                low = (
                    np.sqrt(max(0.0, baseline**2 + ci["ci_95_low"])) - baseline
                    if np.isfinite(baseline)
                    else np.nan
                )
                high = (
                    np.sqrt(max(0.0, baseline**2 + ci["ci_95_high"])) - baseline
                    if np.isfinite(baseline)
                    else np.nan
                )
                p = float(test.get("p_value_unadjusted", 1.0))
                p_values.append(p)
                test_rows.append((idx, low, high, p))
            adjusted = holm_adjust(p_values)
            for (idx, low, high, p), q in zip(test_rows, adjusted):
                table.loc[
                    idx,
                    [
                        "delta_rmse_ci_95_low",
                        "delta_rmse_ci_95_high",
                        "p_value_unadjusted",
                        "p_value_holm",
                    ],
                ] = [low, high, p, q]
        return table

    return calculate(importance, "individual"), calculate(cluster_importance, "cluster")
