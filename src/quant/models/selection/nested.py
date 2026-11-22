"""Nested training-only feature selection for walk-forward research."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd


def inner_selection(
    train_x: pd.DataFrame,
    target: np.ndarray,
    train_rows: np.ndarray,
    feature_sets: dict[str, list[str]],
    all_features: list[str],
    horizon: int,
    boundary: int,
    *,
    seed: int,
    inner_folds: Any,
    assert_partition: Any,
    fit_ridge: Any,
    predict_ridge: Any,
    rmse: Any,
    correlation_clusters: Any,
    feature_groups: Any,
    permute_columns: Any,
    correlation_threshold: float,
    permutation_repeats: int,
) -> tuple[
    list[str], list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]
]:
    """Select stable features, subset size, and cluster representatives internally."""
    folds = inner_folds(train_rows, horizon)
    if len(folds) < 2:
        return (
            [],
            [],
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            {"status": "INSUFFICIENT_EVIDENCE"},
        )
    importance_rows, cluster_rows, representative_rows = [], [], []
    predictors_by_fold: dict[
        str, tuple[dict[str, Any], pd.DataFrame, np.ndarray, np.ndarray]
    ] = {}
    for inner_name, fit_rows, valid_rows in folds:
        assert_partition(fit_rows, valid_rows, horizon, boundary)
        model_x = train_x.loc[:, all_features]
        prediction, state = fit_ridge(
            model_x.iloc[fit_rows], target[fit_rows], model_x.iloc[valid_rows]
        )
        actual = target[valid_rows]
        baseline = rmse(actual, prediction)
        available = state["feature_order"]
        fit_frame = model_x.iloc[fit_rows]
        clusters, _ = correlation_clusters(fit_frame, feature_groups(all_features))
        reps = []
        for cluster_id, members in clusters.groupby("cluster_id", sort=True):
            names = members.feature.tolist()
            coverage = fit_frame[names].notna().mean(axis=0)
            mean_corr = members.set_index(
                "feature"
            ).mean_absolute_correlation_with_cluster.fillna(0.0)
            chosen = sorted(
                names,
                key=lambda f: (float(coverage[f]), float(mean_corr[f]), f),
                reverse=True,
            )[0]
            reps.append(chosen)
            for feature in names:
                cluster_rows.append(
                    {
                        "inner_fold": inner_name,
                        "horizon": horizon,
                        "cluster_id": int(cluster_id),
                        "feature": feature,
                        "members": "|".join(names),
                        "representative_candidate": chosen,
                        "training_rows": len(fit_rows),
                    }
                )
            representative_rows.append(
                {
                    "inner_fold": inner_name,
                    "feature": chosen,
                    "cluster_id": int(cluster_id),
                }
            )
        for feature in all_features:
            if feature not in available:
                importance_rows.append(
                    {
                        "inner_fold": inner_name,
                        "feature": feature,
                        "delta_rmse": np.nan,
                        "positive_importance": False,
                        "rank": np.nan,
                        "status": "BLOCKED_BY_AVAILABILITY",
                    }
                )
                continue
            deltas = []
            for repeat in range(permutation_repeats):
                shuffled = permute_columns(
                    model_x.iloc[valid_rows],
                    [feature],
                    seed=seed + horizon * 100_000 + int(fit_rows[0]) * 101 + repeat,
                )
                deltas.append(rmse(actual, predict_ridge(state, shuffled)) - baseline)
            importance_rows.append(
                {
                    "inner_fold": inner_name,
                    "feature": feature,
                    "delta_rmse": float(np.mean(deltas)),
                    "positive_importance": bool(np.mean(deltas) > 0),
                    "rank": np.nan,
                    "status": "ASSESSED",
                }
            )
        predictors_by_fold[inner_name] = (state, model_x, valid_rows, actual)
        representative_rows.extend([])
        # Keep representative lists in a stable, machine-readable audit record.
        representative_rows.append(
            {
                "inner_fold": inner_name,
                "feature": "__SET__",
                "cluster_id": -1,
                "members": "|".join(reps),
            }
        )

    inner_importance = pd.DataFrame(importance_rows)
    for inner_name, indexes in inner_importance.groupby("inner_fold").groups.items():
        eligible = (
            inner_importance.loc[indexes]
            .dropna(subset=["delta_rmse"])
            .sort_values("delta_rmse", ascending=False)
        )
        inner_importance.loc[eligible.index, "rank"] = np.arange(1, len(eligible) + 1)
    summary = (
        inner_importance.groupby("feature")
        .agg(
            mean_importance=("delta_rmse", "mean"),
            median_importance=("delta_rmse", "median"),
            std_importance=("delta_rmse", "std"),
            positive_folds=("positive_importance", "sum"),
            assessed_folds=("delta_rmse", "count"),
            mean_rank=("rank", "mean"),
        )
        .reindex(all_features)
    )
    summary["positive_folds"] = summary.positive_folds.fillna(0)
    summary["assessed_folds"] = summary.assessed_folds.fillna(0)
    # Candidate order comes only from nested inner validation importance.
    ranked = summary.sort_values(
        ["positive_folds", "mean_importance", "mean_rank"],
        ascending=[False, False, True],
        na_position="last",
    )
    eligible_ranked = ranked.loc[ranked.positive_folds >= len(folds)].index.tolist()
    fallback = not bool(eligible_ranked)
    order = eligible_ranked or ranked.index.tolist()
    order = [feature for feature in order if feature in all_features]
    if not order:
        return (
            [],
            [],
            inner_importance,
            pd.DataFrame(cluster_rows),
            pd.DataFrame(representative_rows),
            {"status": "INSUFFICIENT_EVIDENCE"},
        )
    candidate_sizes = sorted(
        set(min(k, len(order)) for k in (5, 10, 20, 30)) | {len(order)}
    )
    score_rows = []
    for inner_name, (state, model_x, valid_rows, actual) in predictors_by_fold.items():
        for k in candidate_sizes:
            subset = order[:k]
            pred, _ = fit_ridge(
                model_x.iloc[folds[[f[0] for f in folds].index(inner_name)][1]].loc[
                    :, subset
                ],  # nested fit rows
                target[folds[[f[0] for f in folds].index(inner_name)][1]],
                model_x.iloc[valid_rows].loc[:, subset],
            )
            score_rows.append(
                {
                    "inner_fold": inner_name,
                    "candidate_k": k,
                    "feature_set": json.dumps(subset),
                    "rmse": rmse(actual, pred),
                }
            )
    scores = pd.DataFrame(score_rows)
    summary_rows = []
    for k, parts in scores.groupby("candidate_k"):
        vals = parts.rmse.to_numpy(float)
        summary_rows.append(
            {
                "candidate_k": int(k),
                "mean_rmse": float(vals.mean()),
                "standard_error": float(vals.std(ddof=1) / np.sqrt(len(vals)))
                if len(vals) > 1
                else 0.0,
            }
        )
    if summary_rows:
        best = min(row["mean_rmse"] for row in summary_rows)
        best_se = next(
            row["standard_error"] for row in summary_rows if row["mean_rmse"] == best
        )
        chosen_k = min(
            row["candidate_k"]
            for row in summary_rows
            if row["mean_rmse"] <= best + best_se
        )
        stable = order[:chosen_k]
    else:
        chosen_k, stable = min(30, len(order)), order[: min(30, len(order))]
    rep_df = pd.DataFrame(representative_rows)
    inner_reps = rep_df.loc[rep_df.feature.eq("__SET__"), "members"].tolist()
    rep_frequency: dict[str, int] = {}
    for members in inner_reps:
        for feature in set(filter(None, members.split("|"))):
            rep_frequency[feature] = rep_frequency.get(feature, 0) + 1
    reps = [
        feature
        for feature, count in sorted(
            rep_frequency.items(), key=lambda item: (-item[1], item[0])
        )
        if count == len(folds)
    ]
    representative_fallback = False
    if not reps and inner_reps:
        reps = list(dict.fromkeys(inner_reps[-1].split("|")))
        representative_fallback = True
    selection = {
        "status": "SELECTED_INNER_FOLDS"
        if not fallback
        else "INNER_FOLD_RANK_FALLBACK",
        "inner_fold_count": len(folds),
        "stable_feature_count": len(stable),
        "stable_features": stable,
        "stable_candidate_order": order,
        "candidate_size_scores": summary_rows,
        "chosen_k_one_standard_error": chosen_k,
        "rank_fallback_used": fallback,
        "representative_features": reps,
        "representative_frequencies": rep_frequency,
        "representative_recent_inner_fold_fallback": representative_fallback,
        "cluster_threshold": correlation_threshold,
        "permutation_repeats": permutation_repeats,
    }
    return stable, reps, inner_importance, pd.DataFrame(cluster_rows), rep_df, selection


def select_missingness_policy(
    x: pd.DataFrame,
    target: np.ndarray,
    inner: list[tuple[str, np.ndarray, np.ndarray]],
    all_features: list[str],
    *,
    fit_ridge: Any,
    rmse: Any,
) -> tuple[str, pd.DataFrame]:
    records = []
    for inner_name, fit_rows, valid_rows in inner:
        fit_all = x.loc[fit_rows, all_features]
        valid = x.loc[valid_rows, all_features]
        common = valid.notna().all(axis=1).to_numpy()
        if common.sum() < 20:
            continue
        pred_imp, _ = fit_ridge(fit_all, target[fit_rows], valid)
        fit_complete = fit_all.notna().all(axis=1).to_numpy()
        if fit_complete.sum() < 50:
            continue
        pred_cc, _ = fit_ridge(
            fit_all.loc[fit_complete], target[fit_rows][fit_complete], valid.loc[common]
        )
        actual = target[valid_rows][common]
        records.extend(
            [
                {
                    "inner_fold": inner_name,
                    "policy": "train_only_median_imputation",
                    "n": int(len(actual)),
                    "rmse": rmse(actual, pred_imp[common]),
                },
                {
                    "inner_fold": inner_name,
                    "policy": "complete_case",
                    "n": int(len(actual)),
                    "rmse": rmse(actual, pred_cc),
                },
            ]
        )
    scores = pd.DataFrame(records)
    if scores.empty:
        return "INSUFFICIENT_EVIDENCE", scores
    means = scores.groupby("policy").rmse.mean().sort_values()
    return str(means.index[0]), scores
