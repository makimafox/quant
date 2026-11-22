"""Stable feature ranking and inner-validation subset selection."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd


def choose_representatives(
    clusters: pd.DataFrame,
    inner_importance: pd.DataFrame,
    train: pd.DataFrame,
) -> tuple[list[str], dict[int, str]]:
    importance = (
        inner_importance.groupby("feature").delta_rmse.mean().to_dict()
        if len(inner_importance)
        else {}
    )
    chosen = {}
    for cluster_id, members in clusters.groupby("cluster_id", sort=True):
        scores = []
        for row in members.itertuples():
            coverage = float(train[row.feature].notna().mean())
            corr_score = row.mean_absolute_correlation_with_cluster
            corr_score = float(corr_score) if pd.notna(corr_score) else 0.0
            scores.append(
                (
                    float(importance.get(row.feature, 0.0)),
                    coverage,
                    corr_score,
                    row.feature,
                )
            )
        chosen[int(cluster_id)] = sorted(scores, reverse=True)[0][-1]
    return list(chosen.values()), chosen


def select_stable_features(
    inner_importance: pd.DataFrame,
    inner_predictions: pd.DataFrame,
    all_features: list[str],
) -> tuple[list[str], dict[str, Any]]:
    if inner_importance.empty:
        return [], {
            "status": "INSUFFICIENT_EVIDENCE",
            "selected_size": 0,
            "chosen_k": None,
        }
    summary = (
        inner_importance.groupby("feature")
        .agg(
            mean_importance=("delta_rmse", "mean"),
            median_importance=("delta_rmse", "median"),
            std_importance=("delta_rmse", "std"),
            positive_folds=("positive_importance", "sum"),
            inner_folds=("inner_fold", "nunique"),
            mean_rank=("rank", "mean"),
        )
        .reindex(all_features)
    )
    summary["positive_folds"] = summary.positive_folds.fillna(0)
    summary["mean_importance"] = summary.mean_importance.fillna(-np.inf)
    candidates = (
        summary.loc[summary.positive_folds >= np.ceil(summary.inner_folds.max() / 2)]
        .sort_values(
            ["positive_folds", "mean_importance", "mean_rank"],
            ascending=[False, False, True],
        )
        .index.tolist()
    )
    fallback = False
    if not candidates:
        candidates = summary.sort_values(
            ["mean_importance", "mean_rank"], ascending=[False, True]
        ).index.tolist()
        fallback = True
    candidates = [feature for feature in candidates if feature in all_features]
    candidate_sizes = sorted(
        set([min(k, len(candidates)) for k in (5, 10, 20, 30)] + [len(candidates)])
    )
    scored = []
    if len(inner_predictions):
        for k in candidate_sizes:
            selected = set(candidates[:k])
            errors = inner_predictions.loc[
                inner_predictions.features.apply(
                    lambda names: set(json.loads(names)) == selected
                ),
                "rmse",
            ].to_numpy(float)
            if len(errors):
                scored.append(
                    (
                        float(np.mean(errors)),
                        k,
                        float(np.std(errors, ddof=1) / np.sqrt(len(errors)))
                        if len(errors) > 1
                        else 0.0,
                    )
                )
    if scored:
        best_rmse = min(item[0] for item in scored)
        # One-standard-error rule: choose the smallest candidate within one SE of the best.
        best_se = next(item[2] for item in scored if item[0] == best_rmse)
        chosen_k = min(k for rmse, k, _ in scored if rmse <= best_rmse + best_se)
    else:
        chosen_k = min(30, len(candidates))
    selected = candidates[:chosen_k]
    return selected, {
        "status": "SELECTED_INNER_FOLDS"
        if not fallback
        else "INNER_FOLD_RANK_FALLBACK",
        "selected_size": len(selected),
        "chosen_k": chosen_k,
        "candidate_size_scores": [
            {"mean_rmse": rmse, "k": k, "standard_error": se} for rmse, k, se in scored
        ],
        "fallback_used": fallback,
        "inner_feature_order": candidates,
    }


def stable_feature_order(
    inner_importance: pd.DataFrame, count: int = 30
) -> pd.DataFrame:
    """Rank a fixed-size subset using positive frequency and inner-fold importance only."""
    summary = inner_importance.groupby("feature", as_index=False).agg(
        positive_inner_folds=("positive_importance", "sum"),
        assessed_inner_folds=("delta_rmse", "count"),
        mean_delta_rmse=("delta_rmse", "mean"),
        median_delta_rmse=("delta_rmse", "median"),
        importance_std=("delta_rmse", "std"),
        mean_inner_rank=("rank", "mean"),
    )
    summary["mean_delta_rmse"] = summary.mean_delta_rmse.fillna(-np.inf)
    summary["mean_inner_rank"] = summary.mean_inner_rank.fillna(np.inf)
    summary = summary.sort_values(
        ["positive_inner_folds", "mean_delta_rmse", "mean_inner_rank", "feature"],
        ascending=[False, False, True, True],
        kind="stable",
    ).reset_index(drop=True)
    summary["selection_order"] = np.arange(1, len(summary) + 1)
    summary["selected_stable30"] = summary.selection_order.le(count)
    summary["selected_as_positive_in_all_inner_folds"] = (
        summary.positive_inner_folds.eq(summary.assessed_inner_folds)
        & summary.assessed_inner_folds.ge(2)
    )
    return summary
