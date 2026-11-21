"""Leakage-safe nested walk-forward feature importance research for Gold forecasts.

Run from the repository root with ``PYTHONPATH=src python -m
quant.models.feature_importance``. All feature discovery is nested within the
development training window. The previously inspected evaluation period is
never loaded as an outcome for selection or tuning.
"""

from __future__ import annotations

from quant.models.benchmark_metadata import native_benchmark_metadata

import argparse
import hashlib
import json
import subprocess
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster

from quant.eda.datasets import load_dataset
from quant.features.gold import (
    GOLD_CORE_FEATURES, GOLD_COT_FEATURES, GOLD_CROSS_ASSET_FEATURES,
    GOLD_FEATURE_COLUMNS, GOLD_MACRO_FEATURES,
)
from quant.models.feature_correlation import _cluster, _feature_groups, _pair_table
from quant.models.metrics import block_bootstrap_mean_ci, block_bootstrap_mean_test, holm_adjust


DATASET = Path("data/processed/gold-model-dataset-all-features")
CORRELATION_RUN = Path("reports/figures/gold_feature_correlation/2026-11-18_phase_feature_correlation_03")
OUTPUT_ROOT = Path("reports/figures/gold_feature_importance")
BOUNDARY = 2064
HORIZONS = (1, 5, 20)
CORRELATION_THRESHOLD = 0.90
PERMUTATION_REPEATS = 5
INNER_PERMUTATION_REPEATS = 3
BLOCK_LENGTH = 20
BOOTSTRAP_REPLICATES = 300
SEED = 1729


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _target_from_close(close: np.ndarray, horizon: int) -> np.ndarray:
    """Return log(C[t+h]/C[t]) on the original row timeline; trailing rows NaN."""
    target = np.full(len(close), np.nan, dtype=float)
    if horizon < 1 or horizon >= len(close):
        raise ValueError("horizon must be positive and shorter than the timeline")
    target[:-horizon] = np.log(close[horizon:] / close[:-horizon])
    return target


def _assert_temporal_partition(
    train: np.ndarray, validation: np.ndarray, horizon: int, boundary: int,
) -> None:
    """Prove strict boundary and target-window isolation on canonical row ids."""
    train = np.asarray(train, dtype=int)
    validation = np.asarray(validation, dtype=int)
    if len(train) == 0 or len(validation) == 0:
        raise ValueError("nested partitions must be non-empty")
    if np.intersect1d(train, validation).size:
        raise ValueError("training and validation row indices overlap")
    if np.any(train + horizon >= validation.min()):
        raise ValueError("training target windows overlap the later validation period")
    if np.any(validation + horizon >= boundary):
        raise ValueError("validation target crosses the strict development boundary")
    if np.any(train + horizon >= boundary):
        raise ValueError("training target crosses the strict development boundary")


def _inner_folds(outer_train: np.ndarray, horizon: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Two expanding inner validation blocks, purged on original timeline rows."""
    rows = np.sort(np.asarray(outer_train, dtype=int))
    if len(rows) < 300:
        return []
    start = int(rows[0])
    end = int(rows[-1]) + 1
    span = end - start
    cuts = (start + int(span * 0.58), start + int(span * 0.78))
    ends = (cuts[1], end)
    result = []
    for number, (valid_start, valid_end) in enumerate(zip(cuts, ends), 1):
        fit = rows[rows + horizon < valid_start]
        validation = rows[(rows >= valid_start) & (rows < valid_end)]
        if len(fit) < 100 or len(validation) < 30:
            continue
        _assert_temporal_partition(fit, validation, horizon, BOUNDARY)
        result.append((f"inner_{number}", fit, validation))
    return result


def _outer_folds(split: dict[str, Any], horizon: int, boundary: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    folds = []
    for raw in split["outer_walk_forward_splits"]:
        train = np.asarray(raw["train_row_indices"], dtype=int)
        valid = np.asarray(raw["validation_row_indices"], dtype=int)
        valid = valid[valid + horizon < boundary]
        train = train[train + horizon < (valid.min() if len(valid) else boundary)]
        if len(train) < 100 or len(valid) < 30:
            continue
        _assert_temporal_partition(train, valid, horizon, boundary)
        folds.append((f"walk_forward_{raw['fold']}", train, valid))
    return folds


def _autogluon_tuning_partition(
    outer_train: np.ndarray, horizon: int, boundary: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reserve a purged chronological tail for AutoGluon tuning."""
    rows = np.sort(np.asarray(outer_train, dtype=int))
    if len(rows) < 2:
        return np.array([], dtype=int), np.array([], dtype=int)
    tune_start = int(rows[int(len(rows) * 0.80)])
    tune_rows = rows[rows >= tune_start]
    fit_rows = rows[rows + horizon < tune_start]
    if len(fit_rows) and len(tune_rows):
        _assert_temporal_partition(fit_rows, tune_rows, horizon, boundary)
    return fit_rows, tune_rows


def _fit_ridge(
    train_x: pd.DataFrame, train_y: np.ndarray, predict_x: pd.DataFrame, *, alpha: float = 10.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit median imputation and standardization on training rows only."""
    train = train_x.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    predict = predict_x.reindex(columns=train.columns).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    available = train.notna().any(axis=0)
    train, predict = train.loc[:, available], predict.loc[:, available]
    if train.shape[1] == 0:
        raise ValueError("no feature has observed training values")
    median = train.median(axis=0).fillna(0.0).to_numpy(float)
    a, b = train.to_numpy(float), predict.to_numpy(float)
    a = np.where(np.isfinite(a), a, median)
    b = np.where(np.isfinite(b), b, median)
    mean, scale = a.mean(axis=0), a.std(axis=0)
    scale[~np.isfinite(scale) | (scale == 0)] = 1.0
    a, b = (a - mean) / scale, (b - mean) / scale
    a = np.column_stack([np.ones(len(a)), a])
    b = np.column_stack([np.ones(len(b)), b])
    penalty = np.eye(a.shape[1]) * alpha
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(a.T @ a + penalty, a.T @ np.asarray(train_y, float))
    return b @ coefficients, {
        "feature_order": list(train.columns), "median": median.tolist(),
        "mean": mean.tolist(), "scale": scale.tolist(), "coefficients": coefficients.tolist(),
        "alpha": alpha, "fit_rows": len(train_x), "available_feature_count": train.shape[1],
    }


def _predict_ridge(state: dict[str, Any], features: pd.DataFrame) -> np.ndarray:
    columns = state["feature_order"]
    data = features.reindex(columns=columns).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(float)
    median = np.asarray(state["median"], float)
    data = np.where(np.isfinite(data), data, median)
    data = (data - np.asarray(state["mean"])) / np.asarray(state["scale"])
    design = np.column_stack([np.ones(len(data)), data])
    return design @ np.asarray(state["coefficients"], float)


def _block_order(length: int, block_length: int, seed: int) -> np.ndarray:
    chunks = [np.arange(start, min(start + block_length, length)) for start in range(0, length, block_length)]
    order = np.random.default_rng(seed).permutation(len(chunks))
    return np.concatenate([chunks[int(index)] for index in order])


def _permute_columns(frame: pd.DataFrame, columns: list[str], *, seed: int) -> pd.DataFrame:
    """Synchronized contiguous-block permutation preserves within-block dependence."""
    result = frame.copy()
    order = _block_order(len(frame), BLOCK_LENGTH, seed)
    result.loc[:, columns] = frame.iloc[order][columns].to_numpy()
    return result


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(predicted) - np.asarray(actual)) ** 2)))


def _metric_record(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    error = predicted - actual
    actual_sd = float(np.std(actual, ddof=1)) if len(actual) > 1 else 0.0
    pred_sd = float(np.std(predicted, ddof=1)) if len(predicted) > 1 else 0.0
    correlation = float(np.corrcoef(actual, predicted)[0, 1]) if len(actual) > 1 and pred_sd > 0 and actual_sd > 0 else float("nan")
    return {
        "n": int(len(actual)), "return_rmse": _rmse(actual, predicted),
        "return_mae": float(np.mean(np.abs(error))), "forecast_correlation": correlation,
        "directional_accuracy": float(np.mean(np.sign(actual) == np.sign(predicted))),
        "always_positive_directional_accuracy": float(np.mean(actual > 0)),
        "prediction_bias": float(np.mean(error)), "forecast_std": pred_sd,
        "actual_return_std": actual_sd,
        "forecast_to_actual_dispersion_ratio": pred_sd / actual_sd if actual_sd > 0 else float("nan"),
        "prediction_stability_std": pred_sd,
    }


def _correlation_clusters(
    train: pd.DataFrame, groups: dict[str, list[str]], *, threshold: float = CORRELATION_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate fold-local correlations, retaining unsupported pairs as singletons."""
    values = train.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    corr = values.corr(method="pearson", min_periods=30)
    _, tree, _ = _cluster(corr)
    labels = fcluster(tree, t=1 - threshold, criterion="distance")
    group_for = {feature: group for group, features in groups.items() for feature in features}
    records, pair_records = [], []
    for feature, label in zip(values.columns, labels):
        members = [values.columns[i] for i in range(len(labels)) if labels[i] == label]
        pair_corr, pair_n = [], []
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                r = corr.loc[a, b]
                if pd.notna(r):
                    pair_corr.append(abs(float(r)))
                    pair_records.append({"feature_a": a, "feature_b": b, "pearson_correlation": float(r),
                                         "absolute_correlation": abs(float(r)),
                                         "valid_paired_observations": int(values[[a, b]].dropna().shape[0]),
                                         "cluster_id": int(label)})
        records.append({
            "feature": feature, "cluster_id": int(label), "cluster_size": len(members),
            "cluster_members": "|".join(members), "feature_group": group_for.get(feature, "unknown"),
            "training_observations": int(values[feature].notna().sum()),
            "mean_absolute_correlation_with_cluster": float(np.mean(pair_corr)) if pair_corr else np.nan,
            "minimum_cluster_pair_observations": min(
                [int(values[[a, b]].dropna().shape[0]) for i, a in enumerate(members) for b in members[i+1:]],
                default=int(values[feature].notna().sum()),
            ),
        })
    return pd.DataFrame(records), pd.DataFrame(pair_records)


def _feature_sets(columns: list[str]) -> dict[str, list[str]]:
    groups = _feature_groups(columns)
    silver = [name for name in columns if name.startswith("silver_")]
    market = [name for name in columns if name.startswith("market_")]
    silver_cross = [name for name in GOLD_CROSS_ASSET_FEATURES if "silver" in name and name in columns]
    market_cross = [name for name in GOLD_CROSS_ASSET_FEATURES if name not in silver_cross and "gold_minus_sp500" not in name and name in columns]
    macro_cot = [name for name in (*GOLD_MACRO_FEATURES, *GOLD_COT_FEATURES) if name in columns]
    all_gold = list(GOLD_FEATURE_COLUMNS)
    sets = {
        "gold_only": [name for name in GOLD_CORE_FEATURES if name in columns],
        "gold_silver": [*GOLD_CORE_FEATURES, *silver_cross, *silver],
        "gold_market": [*GOLD_CORE_FEATURES, *market_cross, *market],
        "gold_macro_cot": [*GOLD_CORE_FEATURES, *macro_cot],
        "all_features": all_gold + silver + market,
    }
    for name in sets:
        sets[name] = list(dict.fromkeys(column for column in sets[name] if column in columns))
    if set(sets["all_features"]) != set(columns) or any(not sets[name] for name in sets):
        raise ValueError("feature set definitions do not cover the frozen dataset")
    return sets


def _choose_representatives(
    clusters: pd.DataFrame, inner_importance: pd.DataFrame, train: pd.DataFrame,
) -> tuple[list[str], dict[int, str]]:
    importance = (inner_importance.groupby("feature").delta_rmse.mean().to_dict()
                  if len(inner_importance) else {})
    chosen = {}
    for cluster_id, members in clusters.groupby("cluster_id", sort=True):
        scores = []
        for row in members.itertuples():
            coverage = float(train[row.feature].notna().mean())
            corr_score = row.mean_absolute_correlation_with_cluster
            corr_score = float(corr_score) if pd.notna(corr_score) else 0.0
            scores.append((float(importance.get(row.feature, 0.0)), coverage, corr_score, row.feature))
        chosen[int(cluster_id)] = sorted(scores, reverse=True)[0][-1]
    return list(chosen.values()), chosen


def _select_stable_features(
    inner_importance: pd.DataFrame, inner_predictions: pd.DataFrame, all_features: list[str],
) -> tuple[list[str], dict[str, Any]]:
    if inner_importance.empty:
        return [], {"status": "INSUFFICIENT_EVIDENCE", "selected_size": 0, "chosen_k": None}
    summary = inner_importance.groupby("feature").agg(
        mean_importance=("delta_rmse", "mean"), median_importance=("delta_rmse", "median"),
        std_importance=("delta_rmse", "std"), positive_folds=("positive_importance", "sum"),
        inner_folds=("inner_fold", "nunique"), mean_rank=("rank", "mean"),
    ).reindex(all_features)
    summary["positive_folds"] = summary.positive_folds.fillna(0)
    summary["mean_importance"] = summary.mean_importance.fillna(-np.inf)
    candidates = summary.loc[summary.positive_folds >= np.ceil(summary.inner_folds.max() / 2)].sort_values(
        ["positive_folds", "mean_importance", "mean_rank"], ascending=[False, False, True]
    ).index.tolist()
    fallback = False
    if not candidates:
        candidates = summary.sort_values(["mean_importance", "mean_rank"], ascending=[False, True]).index.tolist()
        fallback = True
    candidates = [feature for feature in candidates if feature in all_features]
    candidate_sizes = sorted(set([min(k, len(candidates)) for k in (5, 10, 20, 30)] + [len(candidates)]))
    scored = []
    if len(inner_predictions):
        for k in candidate_sizes:
            selected = set(candidates[:k])
            errors = inner_predictions.loc[inner_predictions.features.apply(
                lambda names: set(json.loads(names)) == selected
            ), "rmse"].to_numpy(float)
            if len(errors):
                scored.append((float(np.mean(errors)), k, float(np.std(errors, ddof=1) / np.sqrt(len(errors))) if len(errors)>1 else 0.0))
    if scored:
        best_rmse = min(item[0] for item in scored)
        # One-standard-error rule: choose the smallest candidate within one SE of the best.
        best_se = next(item[2] for item in scored if item[0] == best_rmse)
        chosen_k = min(k for rmse, k, _ in scored if rmse <= best_rmse + best_se)
    else:
        chosen_k = min(30, len(candidates))
    selected = candidates[:chosen_k]
    return selected, {
        "status": "SELECTED_INNER_FOLDS" if not fallback else "INNER_FOLD_RANK_FALLBACK",
        "selected_size": len(selected), "chosen_k": chosen_k, "candidate_size_scores": [
            {"mean_rmse": rmse, "k": k, "standard_error": se} for rmse, k, se in scored
        ], "fallback_used": fallback, "inner_feature_order": candidates,
    }


def _stable_feature_order(inner_importance: pd.DataFrame, count: int = 30) -> pd.DataFrame:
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
        ascending=[False, False, True, True], kind="stable",
    ).reset_index(drop=True)
    summary["selection_order"] = np.arange(1, len(summary) + 1)
    summary["selected_stable30"] = summary.selection_order.le(count)
    summary["selected_as_positive_in_all_inner_folds"] = (
        summary.positive_inner_folds.eq(summary.assessed_inner_folds)
        & summary.assessed_inner_folds.ge(2)
    )
    return summary


def _group_for_features(columns: list[str]) -> dict[str, str]:
    groups = _feature_groups(columns)
    return {feature: group for group, names in groups.items() for feature in names}


def _inner_selection(
    train_x: pd.DataFrame, target: np.ndarray, train_rows: np.ndarray, feature_sets: dict[str, list[str]],
    all_features: list[str], horizon: int, boundary: int, *, seed: int,
) -> tuple[list[str], list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Select stable features, subset size, and cluster representatives internally."""
    folds = _inner_folds(train_rows, horizon)
    if len(folds) < 2:
        return [], [], pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {"status": "INSUFFICIENT_EVIDENCE"}
    importance_rows, cluster_rows, representative_rows = [], [], []
    predictors_by_fold: dict[str, tuple[dict[str, Any], pd.DataFrame, np.ndarray, np.ndarray]] = {}
    for inner_name, fit_rows, valid_rows in folds:
        _assert_temporal_partition(fit_rows, valid_rows, horizon, boundary)
        model_x = train_x.loc[:, all_features]
        prediction, state = _fit_ridge(model_x.iloc[fit_rows], target[fit_rows], model_x.iloc[valid_rows])
        actual = target[valid_rows]
        baseline = _rmse(actual, prediction)
        available = state["feature_order"]
        fit_frame = model_x.iloc[fit_rows]
        clusters, _ = _correlation_clusters(fit_frame, _feature_groups(all_features))
        reps = []
        for cluster_id, members in clusters.groupby("cluster_id", sort=True):
            names = members.feature.tolist()
            coverage = fit_frame[names].notna().mean(axis=0)
            mean_corr = members.set_index("feature").mean_absolute_correlation_with_cluster.fillna(0.0)
            chosen = sorted(names, key=lambda f: (float(coverage[f]), float(mean_corr[f]), f), reverse=True)[0]
            reps.append(chosen)
            for feature in names:
                cluster_rows.append({"inner_fold": inner_name, "horizon": horizon,
                                     "cluster_id": int(cluster_id), "feature": feature,
                                     "members": "|".join(names), "representative_candidate": chosen,
                                     "training_rows": len(fit_rows)})
            representative_rows.append({"inner_fold": inner_name, "feature": chosen, "cluster_id": int(cluster_id)})
        for feature in all_features:
            if feature not in available:
                importance_rows.append({"inner_fold": inner_name, "feature": feature, "delta_rmse": np.nan,
                                        "positive_importance": False, "rank": np.nan,
                                        "status": "BLOCKED_BY_AVAILABILITY"})
                continue
            deltas = []
            for repeat in range(INNER_PERMUTATION_REPEATS):
                shuffled = _permute_columns(model_x.iloc[valid_rows], [feature],
                                            seed=seed + horizon * 100_000 + int(fit_rows[0]) * 101 + repeat)
                deltas.append(_rmse(actual, _predict_ridge(state, shuffled)) - baseline)
            importance_rows.append({"inner_fold": inner_name, "feature": feature,
                                    "delta_rmse": float(np.mean(deltas)),
                                    "positive_importance": bool(np.mean(deltas) > 0),
                                    "rank": np.nan, "status": "ASSESSED"})
        predictors_by_fold[inner_name] = (state, model_x, valid_rows, actual)
        representative_rows.extend([])
        # Keep representative lists in a stable, machine-readable audit record.
        representative_rows.append({"inner_fold": inner_name, "feature": "__SET__",
                                    "cluster_id": -1, "members": "|".join(reps)})

    inner_importance = pd.DataFrame(importance_rows)
    for inner_name, indexes in inner_importance.groupby("inner_fold").groups.items():
        eligible = inner_importance.loc[indexes].dropna(subset=["delta_rmse"]).sort_values("delta_rmse", ascending=False)
        inner_importance.loc[eligible.index, "rank"] = np.arange(1, len(eligible) + 1)
    summary = inner_importance.groupby("feature").agg(
        mean_importance=("delta_rmse", "mean"), median_importance=("delta_rmse", "median"),
        std_importance=("delta_rmse", "std"), positive_folds=("positive_importance", "sum"),
        assessed_folds=("delta_rmse", "count"), mean_rank=("rank", "mean"),
    ).reindex(all_features)
    summary["positive_folds"] = summary.positive_folds.fillna(0)
    summary["assessed_folds"] = summary.assessed_folds.fillna(0)
    # Candidate order comes only from nested inner validation importance.
    ranked = summary.sort_values(["positive_folds", "mean_importance", "mean_rank"],
                                 ascending=[False, False, True], na_position="last")
    eligible_ranked = ranked.loc[ranked.positive_folds >= len(folds)].index.tolist()
    fallback = not bool(eligible_ranked)
    order = eligible_ranked or ranked.index.tolist()
    order = [feature for feature in order if feature in all_features]
    if not order:
        return [], [], inner_importance, pd.DataFrame(cluster_rows), pd.DataFrame(representative_rows), {"status": "INSUFFICIENT_EVIDENCE"}
    candidate_sizes = sorted(set(min(k, len(order)) for k in (5, 10, 20, 30)) | {len(order)})
    score_rows = []
    for inner_name, (state, model_x, valid_rows, actual) in predictors_by_fold.items():
        for k in candidate_sizes:
            subset = order[:k]
            pred, _ = _fit_ridge(model_x.iloc[folds[[f[0] for f in folds].index(inner_name)][1]].loc[:, subset],  # nested fit rows
                                 target[folds[[f[0] for f in folds].index(inner_name)][1]],
                                 model_x.iloc[valid_rows].loc[:, subset])
            score_rows.append({"inner_fold": inner_name, "candidate_k": k,
                               "feature_set": json.dumps(subset), "rmse": _rmse(actual, pred)})
    scores = pd.DataFrame(score_rows)
    summary_rows = []
    for k, parts in scores.groupby("candidate_k"):
        vals = parts.rmse.to_numpy(float)
        summary_rows.append({"candidate_k": int(k), "mean_rmse": float(vals.mean()),
                             "standard_error": float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0})
    if summary_rows:
        best = min(row["mean_rmse"] for row in summary_rows)
        best_se = next(row["standard_error"] for row in summary_rows if row["mean_rmse"] == best)
        chosen_k = min(row["candidate_k"] for row in summary_rows if row["mean_rmse"] <= best + best_se)
        stable = order[:chosen_k]
    else:
        chosen_k, stable = min(30, len(order)), order[:min(30, len(order))]
    rep_df = pd.DataFrame(representative_rows)
    inner_reps = rep_df.loc[rep_df.feature.eq("__SET__"), "members"].tolist()
    rep_frequency: dict[str, int] = {}
    for members in inner_reps:
        for feature in set(filter(None, members.split("|"))):
            rep_frequency[feature] = rep_frequency.get(feature, 0) + 1
    reps = [feature for feature, count in sorted(rep_frequency.items(), key=lambda item: (-item[1], item[0]))
            if count == len(folds)]
    representative_fallback = False
    if not reps and inner_reps:
        reps = list(dict.fromkeys(inner_reps[-1].split("|")))
        representative_fallback = True
    selection = {"status": "SELECTED_INNER_FOLDS" if not fallback else "INNER_FOLD_RANK_FALLBACK",
                 "inner_fold_count": len(folds), "stable_feature_count": len(stable),
                 "stable_features": stable, "stable_candidate_order": order,
                 "candidate_size_scores": summary_rows, "chosen_k_one_standard_error": chosen_k,
                 "rank_fallback_used": fallback, "representative_features": reps,
                 "representative_frequencies": rep_frequency,
                 "representative_recent_inner_fold_fallback": representative_fallback,
                 "cluster_threshold": CORRELATION_THRESHOLD,
                 "permutation_repeats": INNER_PERMUTATION_REPEATS}
    return stable, reps, inner_importance, pd.DataFrame(cluster_rows), rep_df, selection


def _select_missingness_policy(
    x: pd.DataFrame, target: np.ndarray, inner: list[tuple[str, np.ndarray, np.ndarray]],
    all_features: list[str],
) -> tuple[str, pd.DataFrame]:
    records = []
    for inner_name, fit_rows, valid_rows in inner:
        fit_all = x.loc[fit_rows, all_features]
        valid = x.loc[valid_rows, all_features]
        common = valid.notna().all(axis=1).to_numpy()
        if common.sum() < 20:
            continue
        pred_imp, _ = _fit_ridge(fit_all, target[fit_rows], valid)
        fit_complete = fit_all.notna().all(axis=1).to_numpy()
        if fit_complete.sum() < 50:
            continue
        pred_cc, _ = _fit_ridge(fit_all.loc[fit_complete], target[fit_rows][fit_complete], valid.loc[common])
        actual = target[valid_rows][common]
        records.extend([
            {"inner_fold": inner_name, "policy": "train_only_median_imputation", "n": int(len(actual)),
             "rmse": _rmse(actual, pred_imp[common])},
            {"inner_fold": inner_name, "policy": "complete_case", "n": int(len(actual)),
             "rmse": _rmse(actual, pred_cc)},
        ])
    scores = pd.DataFrame(records)
    if scores.empty:
        return "INSUFFICIENT_EVIDENCE", scores
    means = scores.groupby("policy").rmse.mean().sort_values()
    return str(means.index[0]), scores


def _permutation_importance(
    model_name: str, predict_fn: Any, validation: pd.DataFrame, actual: np.ndarray,
    feature_names: list[str], clusters: pd.DataFrame, *, horizon: int, fold: str, seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    baseline_prediction = np.asarray(predict_fn(validation), float)
    baseline_rmse = _rmse(actual, baseline_prediction)
    individual, grouped, point_diffs = [], [], {}
    for feature_index, feature in enumerate(feature_names):
        deltas, point_losses, permuted = [], [], []
        for repeat in range(PERMUTATION_REPEATS):
            changed = _permute_columns(validation, [feature], seed=seed + feature_index * 1009 + repeat)
            prediction = np.asarray(predict_fn(changed), float)
            permuted.append(_rmse(actual, prediction))
            deltas.append(permuted[-1] - baseline_rmse)
            point_losses.append((prediction - actual) ** 2 - (baseline_prediction - actual) ** 2)
        individual.append({"feature": feature, "model": model_name, "horizon": horizon, "fold": fold,
                           "baseline_rmse": baseline_rmse, "permuted_rmse": float(np.mean(permuted)),
                           "delta_rmse": float(np.mean(deltas)), "importance_std": float(np.std(deltas, ddof=1)),
                           "importance_mean": float(np.mean(deltas)), "importance_uncertainty": float(np.std(deltas, ddof=1)),
                           "positive_importance": bool(np.mean(deltas) > 0), "permutation_repeats": PERMUTATION_REPEATS,
                           "permutation_method": f"synchronized contiguous blocks, length={BLOCK_LENGTH}"})
        point_diffs[feature] = np.mean(np.stack(point_losses), axis=0)
    if individual:
        ranked = sorted(individual, key=lambda row: row["delta_rmse"], reverse=True)
        for rank, row in enumerate(ranked, 1):
            row["importance_rank"] = rank
    for cluster_id, part in clusters.groupby("cluster_id", sort=True):
        members = [name for name in part.feature.tolist() if name in feature_names]
        if not members:
            continue
        deltas, permuted, point_losses = [], [], []
        for repeat in range(PERMUTATION_REPEATS):
            changed = _permute_columns(validation, members,
                                       seed=seed + int(cluster_id) * 65537 + repeat)
            prediction = np.asarray(predict_fn(changed), float)
            permuted.append(_rmse(actual, prediction))
            deltas.append(permuted[-1] - baseline_rmse)
            point_losses.append((prediction - actual) ** 2 - (baseline_prediction - actual) ** 2)
        signature = "cluster::" + "|".join(sorted(members))
        point_diffs[signature] = np.mean(np.stack(point_losses), axis=0)
        grouped.append({"cluster_id": int(cluster_id), "members": "|".join(members),
                        "cluster_size": len(members), "model": model_name,
                        "horizon": horizon, "fold": fold, "baseline_rmse": baseline_rmse,
                        "permuted_rmse": float(np.mean(permuted)), "delta_rmse": float(np.mean(deltas)),
                        "importance_std": float(np.std(deltas, ddof=1)),
                        "importance_uncertainty": float(np.std(deltas, ddof=1)),
                        "positive_importance": bool(np.mean(deltas) > 0),
                        "permutation_repeats": PERMUTATION_REPEATS,
                        "permutation_method": f"synchronized contiguous blocks, length={BLOCK_LENGTH}"})
    return individual, grouped, point_diffs


def _fit_autogluon(
    train_x: pd.DataFrame, train_y: np.ndarray, tune_x: pd.DataFrame, tune_y: np.ndarray,
    eval_x: pd.DataFrame, model_dir: Path, time_limit: int,
) -> tuple[np.ndarray, Any, list[str]]:
    """Train native-missing AutoGluon with a purged chronological tuning tail."""
    from autogluon.tabular import TabularPredictor

    available = train_x.notna().any(axis=0)
    columns = train_x.columns[available].tolist()
    if not columns:
        raise ValueError("AutoGluon has no feature columns with training observations")
    train_data = train_x.loc[:, columns].copy()
    tune_data = tune_x.loc[:, columns].copy()
    train_data["target"] = np.asarray(train_y, float)
    tune_data["target"] = np.asarray(tune_y, float)
    model_dir.mkdir(parents=True, exist_ok=False)
    predictor = TabularPredictor(
        label="target", problem_type="regression", eval_metric="root_mean_squared_error",
        path=str(model_dir / "predictor"), verbosity=0,
        learner_kwargs={"random_state": SEED},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predictor.fit(
            train_data=train_data, tuning_data=tune_data,
            presets="medium_quality_faster_train", time_limit=time_limit,
            num_bag_folds=0, num_stack_levels=0,
        )
    predictions = predictor.predict(eval_x.loc[:, columns]).to_numpy(float)
    return predictions, predictor, columns


def _autogluon_inner_features(predictor: Any, frame: pd.DataFrame) -> np.ndarray:
    return predictor.predict(frame).to_numpy(float)


def _ensure_reference_correlation(reference_dir: Path, columns: list[str]) -> dict[str, str]:
    matrix_path = reference_dir / "correlation_matrix.csv"
    clusters_path = reference_dir / "feature_clusters.csv"
    manifest_path = reference_dir / "manifest.json"
    if not all(path.is_file() for path in (matrix_path, clusters_path, manifest_path)):
        raise FileNotFoundError("completed phase-one correlation outputs are required as reference material")
    matrix = pd.read_csv(matrix_path, index_col=0)
    memberships = pd.read_csv(clusters_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if list(matrix.columns) != columns or list(matrix.index) != columns or len(memberships) != len(columns):
        raise ValueError("phase-one correlation reference does not match the current 117-feature order")
    if manifest.get("sample_window", {}).get("excluded_evaluation_rows") != 516:
        raise ValueError("phase-one correlation reference has an unexpected validation boundary")
    return {"matrix_sha256": _digest(matrix_path), "membership_sha256": _digest(clusters_path),
            "manifest_sha256": _digest(manifest_path)}


def _metric_row(
    actual: np.ndarray, predicted: np.ndarray, zero: np.ndarray, *, model: str,
    feature_set: str, horizon: int, fold: str, train_count: int, feature_count: int,
) -> dict[str, Any]:
    metrics = _metric_record(actual, predicted)
    zero_rmse = _rmse(actual, zero)
    return {"model": model, "feature_set": feature_set, "horizon": horizon,
            "fold": fold, "training_rows": train_count, "feature_count": feature_count,
            **metrics, "zero_return_rmse": zero_rmse,
            "rmse_improvement_vs_zero": zero_rmse - metrics["return_rmse"],
            "rmse_improvement_fraction_vs_zero": (zero_rmse - metrics["return_rmse"]) / zero_rmse if zero_rmse else np.nan}


def _paired_error_evidence(predictions: pd.DataFrame) -> pd.DataFrame:
    """Fold-wise metrics with paired moving-block uncertainty versus zero return."""
    rows = []
    for (horizon, model, feature_set, fold), part in predictions.groupby(
        ["horizon", "model", "feature_set", "fold"], sort=False
    ):
        actual = part.actual_return.to_numpy(float)
        predicted = part.predicted_return.to_numpy(float)
        zero_losses = actual ** 2
        candidate_losses = (predicted - actual) ** 2
        improvement = zero_losses - candidate_losses
        ci = block_bootstrap_mean_ci(improvement, replicates=BOOTSTRAP_REPLICATES,
                                     seed=SEED + int(horizon) * 101 + int(part.original_timeline_index.min()))
        test = block_bootstrap_mean_test(improvement, replicates=BOOTSTRAP_REPLICATES,
                                         seed=SEED + int(horizon) * 211 + int(part.original_timeline_index.min()))
        rows.append({"horizon": int(horizon), "model": model, "feature_set": feature_set,
                     "fold": fold, "paired_mse_improvement_vs_zero": float(improvement.mean()),
                     "paired_mse_ci_95_low": ci["ci_95_low"], "paired_mse_ci_95_high": ci["ci_95_high"],
                     "paired_p_value_unadjusted": test["p_value_unadjusted"],
                     "dependence_aware_method": ci["method"], "block_length": ci["block_length"],
                     "bootstrap_replicates": BOOTSTRAP_REPLICATES})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["paired_p_value_holm"] = np.nan
        for (horizon, model), indexes in frame.groupby(["horizon", "model"]).groups.items():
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
        records.append({
            "horizon": int(horizon), "feature": feature, "feature_group": part.feature_group.iloc[0],
            "mean_importance": float(np.mean(values)) if len(values) else np.nan,
            "median_importance": float(np.median(values)) if len(values) else np.nan,
            "importance_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "positive_importance_frequency": float(np.mean(values > 0)),
            "folds_assessed": int(len(values)), "mean_rank": float(np.nanmean(ranks)) if len(ranks) else np.nan,
            "rank_std": float(np.nanstd(ranks, ddof=1)) if np.isfinite(ranks).sum() > 1 else np.nan,
            "rank_consistency": float(1 / (1 + np.nanstd(ranks, ddof=1))) if np.isfinite(ranks).sum() > 1 else np.nan,
            "fold_positive_frequency_mean": float(p.mean()),
            "research_decision": "INSUFFICIENT_EVIDENCE",
        })
    stable = pd.DataFrame(records)
    # Paired block-bootstrap tests on out-of-fold squared-error deltas, Holm by horizon.
    return stable


def _paired_subset_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if predictions.empty:
        return pd.DataFrame()
    for (horizon, model, fold), part in predictions.groupby(["horizon", "model", "fold"], sort=False):
        full = part.loc[part.feature_set.eq("all_features")].set_index("original_timeline_index")
        if full.empty:
            continue
        full_loss = (full.predicted_return - full.actual_return) ** 2
        for feature_set, candidate in part.groupby("feature_set", sort=False):
            if feature_set == "all_features":
                continue
            current = candidate.set_index("original_timeline_index")
            common = full.index.intersection(current.index)
            if len(common) < 30:
                continue
            delta = ((full.loc[common, "predicted_return"] - full.loc[common, "actual_return"]) ** 2
                     - (current.loc[common, "predicted_return"] - current.loc[common, "actual_return"]) ** 2).to_numpy(float)
            ci = block_bootstrap_mean_ci(delta, replicates=BOOTSTRAP_REPLICATES,
                                         seed=SEED + int(horizon) * 31 + len(feature_set) + int(common[0]))
            test = block_bootstrap_mean_test(delta, replicates=BOOTSTRAP_REPLICATES,
                                             seed=SEED + int(horizon) * 47 + len(feature_set) + int(common[0]))
            rows.append({"horizon": int(horizon), "model": model, "fold": fold,
                         "feature_set": feature_set, "n_paired": len(common),
                         "paired_mse_improvement_vs_full": float(delta.mean()),
                         "paired_mse_ci_95_low": ci["ci_95_low"],
                         "paired_mse_ci_95_high": ci["ci_95_high"],
                         "p_value_unadjusted": test["p_value_unadjusted"],
                         "same_evaluation_timestamps": True,
                         "dependence_aware_method": ci["method"], "block_length": ci["block_length"]})
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_value_holm"] = np.nan
        for (horizon, model), indexes in result.groupby(["horizon", "model"]).groups.items():
            result.loc[indexes, "p_value_holm"] = holm_adjust(
                result.loc[indexes, "p_value_unadjusted"].fillna(1).tolist()
            )
    return result


def _paired_oof_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    """Paired OOF loss comparisons pooled over disjoint outer validation blocks."""
    rows = []
    for (horizon, model), part in predictions.groupby(["horizon", "model"], sort=False):
        full = part.loc[part.feature_set.eq("all_features")].set_index("original_timeline_index")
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
            delta = ((full.loc[common, "predicted_return"] - full.loc[common, "actual_return"]) ** 2
                     - (candidate.loc[common, "predicted_return"] - candidate.loc[common, "actual_return"]) ** 2).to_numpy(float)
            ci = block_bootstrap_mean_ci(delta, replicates=BOOTSTRAP_REPLICATES,
                                         seed=SEED + int(horizon) * 1301 + len(feature_set))
            test = block_bootstrap_mean_test(delta, replicates=BOOTSTRAP_REPLICATES,
                                             seed=SEED + int(horizon) * 1601 + len(feature_set))
            rows.append({"horizon": int(horizon), "model": model, "feature_set": feature_set,
                         "paired_oof_rows": len(common), "folds_assessed": candidate.fold.nunique(),
                         "paired_mse_improvement_vs_full": float(delta.mean()),
                         "paired_mse_ci_95_low": ci["ci_95_low"], "paired_mse_ci_95_high": ci["ci_95_high"],
                         "p_value_unadjusted": test["p_value_unadjusted"],
                         "dependence_aware_method": ci["method"], "block_length": ci["block_length"]})
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_value_holm"] = np.nan
        for (horizon, model), indexes in result.groupby(["horizon", "model"]).groups.items():
            result.loc[indexes, "p_value_holm"] = holm_adjust(
                result.loc[indexes, "p_value_unadjusted"].fillna(1).tolist()
            )
    return result


def _attach_importance_uncertainty(
    importance: pd.DataFrame, cluster_importance: pd.DataFrame,
    point_rows: pd.DataFrame, predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if point_rows.empty:
        return importance, cluster_importance
    base_rmse = {}
    for (horizon, model), part in predictions.loc[predictions.feature_set.eq("all_features")].groupby(["horizon", "model"]):
        base_rmse[(int(horizon), model)] = _rmse(part.actual_return.to_numpy(float), part.predicted_return.to_numpy(float))

    def calculate(table: pd.DataFrame, prefix: str) -> pd.DataFrame:
        if table.empty:
            return table
        table = table.copy()
        for col in ("delta_rmse_ci_95_low", "delta_rmse_ci_95_high", "p_value_unadjusted", "p_value_holm"):
            table[col] = np.nan
        key_col = "importance_key"
        for (horizon, model), table_indexes in table.groupby(["horizon", "model"]).groups.items():
            test_rows = []
            p_values = []
            for idx in table_indexes:
                row = table.loc[idx]
                key = row["feature"] if "feature" in row else "cluster::" + "|".join(sorted(str(row.members).split("|")))
                delta = point_rows.loc[(point_rows.horizon.eq(horizon)) & point_rows.model.eq(model)
                                       & point_rows.importance_key.eq(key)].sort_values(
                                           ["fold", "original_timeline_index"]
                                       ).paired_squared_error_delta.to_numpy(float)
                if len(delta) < 30:
                    p_values.append(1.0)
                    test_rows.append((idx, np.nan, np.nan, np.nan))
                    continue
                ci = block_bootstrap_mean_ci(delta, replicates=BOOTSTRAP_REPLICATES,
                                             seed=SEED + int(horizon) * 719 + idx)
                test = block_bootstrap_mean_test(delta, replicates=BOOTSTRAP_REPLICATES,
                                                 seed=SEED + int(horizon) * 919 + idx)
                baseline = base_rmse.get((int(horizon), model), np.nan)
                low = np.sqrt(max(0.0, baseline ** 2 + ci["ci_95_low"])) - baseline if np.isfinite(baseline) else np.nan
                high = np.sqrt(max(0.0, baseline ** 2 + ci["ci_95_high"])) - baseline if np.isfinite(baseline) else np.nan
                p = float(test.get("p_value_unadjusted", 1.0))
                p_values.append(p)
                test_rows.append((idx, low, high, p))
            adjusted = holm_adjust(p_values)
            for (idx, low, high, p), q in zip(test_rows, adjusted):
                table.loc[idx, ["delta_rmse_ci_95_low", "delta_rmse_ci_95_high",
                                "p_value_unadjusted", "p_value_holm"]] = [low, high, p, q]
        return table

    return calculate(importance, "individual"), calculate(cluster_importance, "cluster")


def _save_figure(fig: plt.Figure, output: Path, stem: str) -> list[str]:
    files = []
    for extension in ("png", "svg", "pdf"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=300 if extension == "png" else None, bbox_inches="tight")
        files.append(path.name)
    plt.close(fig)
    return files


def _plot_heatmap(matrix: pd.DataFrame, title: str, *, cmap: str = "vlag", center: float | None = 0,
                  figsize: tuple[float, float] = (12, 10), cbar: str = "Value") -> plt.Figure:
    import seaborn as sns
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(matrix, ax=ax, cmap=cmap, center=center, mask=matrix.isna(),
                cbar_kws={"label": cbar}, xticklabels=True, yticklabels=True)
    ax.set_title(title, pad=14)
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelrotation=0, labelsize=7)
    fig.tight_layout()
    return fig


def _write_figures(
    run_dir: Path, importance: pd.DataFrame, cluster_stability: pd.DataFrame,
    metrics: pd.DataFrame, aggregate: pd.DataFrame, missingness: pd.DataFrame,
    stability: pd.DataFrame, stable_frequency: pd.DataFrame,
    membership: pd.DataFrame, split_records: list[dict[str, Any]],
) -> dict[str, list[str]]:
    base = run_dir.name
    files: dict[str, list[str]] = {}
    ridge = importance.loc[importance.model.eq("ridge") & importance.delta_rmse.notna()].copy()
    # 01 Individual feature importance, fold uncertainty shown as error bars.
    fig, axes = plt.subplots(1, 3, figsize=(21, 12), sharex=False)
    for ax, horizon in zip(axes, HORIZONS):
        part = ridge.loc[ridge.horizon.eq(horizon)].groupby("feature").agg(
            mean=("delta_rmse", "mean"), sd=("delta_rmse", "std"),
        ).sort_values("mean", ascending=False).head(30).sort_values("mean")
        if part.empty:
            ax.text(.5, .5, "Insufficient importance evidence", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.barh(part.index, part["mean"], xerr=part["sd"].fillna(0), color="#3569A8", alpha=.9)
            ax.axvline(0, color="black", lw=.8)
        ax.set_title(f"H{horizon}: top features")
        ax.set_xlabel("Permutation ΔRMSE (positive = loss worsens)")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("01 | Individual feature importance (Ridge, outer validation)", y=1.01)
    fig.tight_layout()
    files["01_individual_top30"] = _save_figure(fig, run_dir, f"{base}_01_individual_top30")

    # 02 Grouped cluster permutation importance.
    fig, axes = plt.subplots(1, 3, figsize=(21, 10))
    for ax, horizon in zip(axes, HORIZONS):
        part = cluster_stability.loc[cluster_stability.horizon.eq(horizon)].sort_values(
            "mean_delta_rmse", ascending=False
        ).head(15).sort_values("mean_delta_rmse") if len(cluster_stability) else pd.DataFrame()
        if part.empty:
            ax.text(.5, .5, "No stable cluster signatures", ha="center", va="center", transform=ax.transAxes)
        else:
            labels = [f"{int(r.cluster_size)} features: {str(r.members)[:45]}" for r in part.itertuples()]
            ax.barh(labels, part.mean_delta_rmse, color="#7A5195")
            ax.axvline(0, color="black", lw=.8)
        ax.set_title(f"H{horizon}")
        ax.set_xlabel("Mean joint ΔRMSE")
        ax.tick_params(axis="y", labelsize=6)
    fig.suptitle("02 | Correlated cluster importance across outer folds", y=1.01)
    fig.tight_layout()
    files["02_grouped_cluster_importance"] = _save_figure(fig, run_dir, f"{base}_02_grouped_cluster_importance")

    # 03 Cross-horizon importance heatmap.
    top = (ridge.groupby("feature").delta_rmse.mean().sort_values(ascending=False).head(35).index.tolist()
           if len(ridge) else [])
    heat = (ridge.loc[ridge.feature.isin(top)].pivot_table(index="feature", columns="horizon",
                                                           values="delta_rmse", aggfunc="mean")
            .reindex(index=top) if top else pd.DataFrame())
    files["03_importance_by_horizon"] = _save_figure(
        _plot_heatmap(heat, "03 | Individual permutation importance across horizons",
                      cbar="Mean outer-fold ΔRMSE", figsize=(10, max(9, .28 * max(1, len(heat))))),
        run_dir, f"{base}_03_importance_by_horizon")

    # 04 Importance values across all outer folds for the most informative features.
    fig, ax = plt.subplots(figsize=(14, 9))
    top15 = ridge.loc[ridge.horizon.eq(1)].groupby("feature").delta_rmse.mean().nlargest(15).index.tolist()
    if top15:
        plot = ridge.loc[ridge.feature.isin(top15)]
        for feature, part in plot.groupby("feature"):
            ax.plot(part.fold, part.delta_rmse, marker="o", alpha=.7, label=feature)
        ax.axhline(0, color="black", lw=.8)
        ax.set_ylabel("Permutation ΔRMSE")
        ax.legend(loc="center left", bbox_to_anchor=(1, .5), fontsize=7)
    else:
        ax.text(.5, .5, "Insufficient importance evidence", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("04 | H1 feature importance stability across chronological folds")
    ax.set_xlabel("Outer validation fold")
    fig.tight_layout()
    files["04_importance_stability"] = _save_figure(fig, run_dir, f"{base}_04_importance_stability")

    # 05 Inner-fold stable feature selection frequency.
    fig, axes = plt.subplots(1, 3, figsize=(18, 10))
    for ax, horizon in zip(axes, HORIZONS):
        part = stable_frequency.loc[stable_frequency.horizon.eq(horizon)].sort_values(
            "selection_frequency", ascending=False
        ).head(30).sort_values("selection_frequency") if len(stable_frequency) else pd.DataFrame()
        if len(part):
            ax.barh(part.feature, part.selection_frequency, color="#2A9D8F")
        else:
            ax.text(.5, .5, "No selected features", ha="center", va="center", transform=ax.transAxes)
        ax.set(xlim=(0, 1), title=f"H{horizon}", xlabel="Outer folds selected")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("05 | Feature selection frequency from nested inner folds", y=1.01)
    fig.tight_layout()
    files["05_selection_frequency"] = _save_figure(fig, run_dir, f"{base}_05_selection_frequency")

    # 06 Fold-local correlation cluster membership. Cluster IDs are local to each column/fold.
    if len(membership):
        membership = membership.copy()
        membership["fold_horizon"] = membership.fold + " H" + membership.horizon.astype(str)
        cluster_map = membership.pivot(index="feature", columns="fold_horizon", values="cluster_id")
        feature_order = list(GOLD_FEATURE_COLUMNS) + [c for c in cluster_map.index if c not in GOLD_FEATURE_COLUMNS]
        cluster_map = cluster_map.reindex(index=feature_order)
    else:
        cluster_map = pd.DataFrame()
    files["06_correlation_cluster_membership"] = _save_figure(
        _plot_heatmap(cluster_map, "06 | Training-only cluster membership by outer fold",
                      cmap="tab20", center=None, figsize=(14, 24), cbar="Fold-local cluster ID"),
        run_dir, f"{base}_06_correlation_cluster_membership")

    # 07 Feature-group ablations.
    fig, axes = plt.subplots(1, 3, figsize=(20, 8), sharey=True)
    for ax, horizon in zip(axes, HORIZONS):
        part = aggregate.loc[aggregate.horizon.eq(horizon) & aggregate.model.isin(["ridge", "autogluon"])]
        for model, subset in part.groupby("model"):
            subset = subset.loc[subset.feature_set.isin(["gold_only", "gold_silver", "gold_market", "gold_macro_cot", "all_features"])]
            ax.plot(subset.feature_set, subset.mean_rmse, marker="o", label=model)
        ax.set_title(f"H{horizon}")
        ax.set_ylabel("Mean outer-fold return RMSE")
        ax.tick_params(axis="x", labelrotation=40)
        ax.legend()
    fig.suptitle("07 | Feature-group ablation on identical outer validation timestamps", y=1.02)
    fig.tight_layout()
    files["07_feature_group_ablation"] = _save_figure(fig, run_dir, f"{base}_07_feature_group_ablation")

    # 08 Full versus reduced subsets.
    fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)
    for ax, horizon in zip(axes, HORIZONS):
        part = aggregate.loc[aggregate.horizon.eq(horizon)
                             & aggregate.feature_set.isin(["all_features", "stable_features", "cluster_representatives"])
                             & aggregate.model.isin(["ridge", "autogluon"])]
        for model, subset in part.groupby("model"):
            ax.plot(subset.feature_set, subset.mean_rmse, marker="o", label=model)
        ax.set_title(f"H{horizon}")
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend()
    fig.suptitle("08 | Full 117-feature versus nested reduced sets", y=1.02)
    fig.tight_layout()
    files["08_full_vs_reduced"] = _save_figure(fig, run_dir, f"{base}_08_full_vs_reduced")

    # 09 Missingness and performance coverage.
    fig, axes = plt.subplots(1, 3, figsize=(19, 8), sharey=False)
    for ax, horizon in zip(axes, HORIZONS):
        part = missingness.loc[missingness.horizon.eq(horizon)
                               & missingness.comparison_window.isin(["all_common_validation_timestamps",
                                                                     "paired_complete_case_timestamps",
                                                                     "outer_validation_frozen_by_inner_selection"])]
        if len(part):
            means = part.groupby("policy").agg(rmse=("return_rmse", "mean"),
                                                coverage=("evaluation_retention_fraction", "mean"))
            ax.bar(means.index, means.rmse, color="#E07A5F")
            ax.set_ylabel("Return RMSE")
            ax.tick_params(axis="x", labelrotation=45)
            right = ax.twinx()
            right.plot(np.arange(len(means)), means.coverage, color="#2A9D8F", marker="o")
            right.set_ylim(0, 1.05)
            right.set_ylabel("Evaluation retention")
        ax.set_title(f"H{horizon}")
    fig.suptitle("09 | Missing-data policy: paired prediction error and sample coverage", y=1.02)
    fig.tight_layout()
    files["09_missingness_coverage"] = _save_figure(fig, run_dir, f"{base}_09_missingness_coverage")

    # 10 Forecast correlation by feature set.
    forecast_corr = metrics.loc[metrics.model.eq("ridge")].pivot_table(
        index="feature_set", columns="horizon", values="mean_forecast_correlation", aggfunc="mean",
    )
    files["10_forecast_correlation_by_subset"] = _save_figure(
        _plot_heatmap(forecast_corr, "10 | Forecast correlation with realized returns by feature set",
                      cmap="vlag", center=0, figsize=(10, 7), cbar="Forecast correlation"),
        run_dir, f"{base}_10_forecast_correlation_by_subset")

    # 11 Directional accuracy compared with an always-positive decision rule.
    fig, axes = plt.subplots(1, 3, figsize=(20, 8), sharey=True)
    for ax, horizon in zip(axes, HORIZONS):
        part = metrics.loc[metrics.horizon.eq(horizon) & metrics.model.eq("ridge")]
        if len(part):
            xloc = np.arange(len(part))
            ax.bar(xloc - .18, part.mean_directional_accuracy, width=.36, label="Forecast")
            ax.bar(xloc + .18, part.mean_always_positive_accuracy, width=.36, label="Always positive")
            ax.set_xticks(xloc, part.feature_set, rotation=45, ha="right")
            ax.legend()
        ax.set_ylim(0, 1)
        ax.set_title(f"H{horizon}")
        ax.set_ylabel("Directional accuracy")
    fig.suptitle("11 | Directional accuracy versus always-positive baseline", y=1.02)
    fig.tight_layout()
    files["11_directional_accuracy"] = _save_figure(fig, run_dir, f"{base}_11_directional_accuracy")

    # 12 Original-timeline nested split map.
    fig, ax = plt.subplots(figsize=(16, max(8, .42 * len(split_records))))
    ylabels = []
    for row_i, record in enumerate(split_records):
        horizon, fold = record["horizon"], record["fold"]
        train = record["outer_train_indices"]
        valid = record["outer_validation_indices"]
        ylabels.append(f"H{horizon} {fold}")
        ax.barh(row_i, max(train) - min(train) + 1, left=min(train), height=.55,
                color="#B8C4CC", label="Outer training" if row_i == 0 else None)
        ax.barh(row_i, max(valid) - min(valid) + 1, left=min(valid), height=.55,
                color="#3569A8", label="Outer validation" if row_i == 0 else None)
        for inner in record["inner_folds"]:
            v = inner["validation_indices"]
            ax.barh(row_i, max(v) - min(v) + 1, left=min(v), height=.18,
                    color="#E9C46A", label="Inner validation" if row_i == 0 and inner["name"] == record["inner_folds"][0]["name"] else None)
    ax.axvline(BOUNDARY, color="#C1121F", ls="--", label="Inspected-period boundary 2064")
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set_xlabel("Original canonical timeline row index")
    ax.set_title("12 | Nested walk-forward partitions and strict evaluation boundary")
    ax.legend(loc="upper center", ncol=4)
    ax.invert_yaxis()
    fig.tight_layout()
    files["12_nested_evaluation_timeline"] = _save_figure(fig, run_dir, f"{base}_12_nested_evaluation_timeline")
    return files


def _cluster_fold_stability(membership: pd.DataFrame) -> pd.DataFrame:
    """Descriptive Jaccard overlap of same-cluster feature pairs across folds."""
    rows = []
    for horizon, part in membership.groupby("horizon"):
        pair_sets: dict[str, set[tuple[str, str]]] = {}
        for fold, fold_rows in part.groupby("fold"):
            pairs = set()
            for _, members in fold_rows.groupby("cluster_id"):
                names = sorted(members.feature.tolist())
                pairs.update((names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names)))
            pair_sets[fold] = pairs
        folds = sorted(pair_sets)
        for i, left in enumerate(folds):
            for right in folds[i + 1:]:
                union = pair_sets[left] | pair_sets[right]
                intersection = pair_sets[left] & pair_sets[right]
                rows.append({"horizon": int(horizon), "fold_a": left, "fold_b": right,
                             "co_cluster_pair_count_a": len(pair_sets[left]),
                             "co_cluster_pair_count_b": len(pair_sets[right]),
                             "shared_co_cluster_pairs": len(intersection),
                             "union_co_cluster_pairs": len(union),
                             "jaccard_co_cluster_stability": len(intersection) / len(union) if union else 1.0})
    return pd.DataFrame(rows)


def _prediction_correlation(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (horizon, model), part in predictions.loc[predictions.feature_set.isin([
        "gold_only", "gold_silver", "gold_market", "gold_macro_cot", "all_features",
        "cluster_representatives", "stable_features",
    ])].groupby(["horizon", "model"]):
        pivot = part.pivot(index="original_timeline_index", columns="feature_set", values="predicted_return")
        matrix = pivot.corr()
        for a in matrix.index:
            for b in matrix.columns:
                rows.append({"horizon": int(horizon), "model": model, "feature_set_a": a,
                             "feature_set_b": b, "prediction_correlation": matrix.loc[a, b],
                             "common_timestamps": int(pivot[[a, b]].dropna().shape[0])})
    return pd.DataFrame(rows)


def _missingness_distribution_shift(x: pd.DataFrame, train_rows: np.ndarray,
                                    feature_groups: dict[str, list[str]]) -> pd.DataFrame:
    data = x.loc[train_rows]
    complete = data.notna().all(axis=1)
    group_for = {feature: group for group, features in feature_groups.items() for feature in features}
    records = []
    for feature in data.columns:
        observed = data[feature].dropna().to_numpy(float)
        complete_values = data.loc[complete, feature].dropna().to_numpy(float)
        pooled = np.sqrt((np.var(observed, ddof=1) + np.var(complete_values, ddof=1)) / 2) if len(observed)>1 and len(complete_values)>1 else np.nan
        records.append({"feature": feature, "feature_group": group_for.get(feature, "unknown"),
                        "training_rows": len(data), "complete_case_rows": int(complete.sum()),
                        "observed_feature_rows": int(len(observed)),
                        "missingness_rate": float(data[feature].isna().mean()),
                        "all_observed_mean": float(np.mean(observed)) if len(observed) else np.nan,
                        "complete_case_mean": float(np.mean(complete_values)) if len(complete_values) else np.nan,
                        "standardized_mean_difference": ((float(np.mean(complete_values)) - float(np.mean(observed))) / pooled
                                                          if len(complete_values) and len(observed) and pooled and np.isfinite(pooled) else np.nan),
                        "interpretation": "descriptive coverage shift; not imputed or causal"})
    return pd.DataFrame(records)


def run_research(
    dataset_dir: Path = DATASET, correlation_dir: Path = CORRELATION_RUN,
    output_root: Path = OUTPUT_ROOT, *,
    include_autogluon: bool = True, ag_time_limit: int = 15,
) -> Path:
    """Run nested feature research and write an immutable, hash-manifested bundle."""
    x_full, _, metadata_full, contract = load_dataset(dataset_dir, mode="exploratory_unverified")
    if list(x_full.columns) != list(contract.get("feature_columns", [])) or len(x_full.columns) != 117:
        raise ValueError("dataset does not match its frozen 117-feature contract")
    split_path = dataset_dir / contract["development_split"]["path"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    boundary = int(split["final_development_split"]["evaluation_row_indices"][0])
    if boundary != BOUNDARY:
        raise ValueError(f"expected frozen inspected-evaluation boundary {BOUNDARY}; found {boundary}")
    # Only rows through boundary-1 enter any target, correlation, selection, or model operation.
    x = x_full.iloc[:boundary].reset_index(drop=True).copy()
    metadata = metadata_full.iloc[:boundary].reset_index(drop=True).copy()
    if len(x) != boundary or len(metadata) != boundary:
        raise ValueError("canonical development prefix is shorter than the inspected-period boundary")
    dates = pd.to_datetime(metadata.observation_date, errors="coerce")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("canonical timeline dates must be valid, unique, and chronological")
    close = pd.to_numeric(metadata.origin_gold_close, errors="coerce").to_numpy(float)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("development Gold closes must be finite and positive")
    original_indices = np.arange(boundary, dtype=int)
    groups = _feature_groups(list(x.columns))
    feature_sets = _feature_sets(list(x.columns))
    reference_hashes = _ensure_reference_correlation(correlation_dir, list(x.columns))
    output_root.mkdir(parents=True, exist_ok=True)
    base_name = f"{date.today().isoformat()}_phase_feature_importance"
    run_dir = output_root / base_name
    suffix = 2
    while run_dir.exists():
        run_dir = output_root / f"{base_name}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True)
    (run_dir / "models").mkdir()

    importances: list[dict[str, Any]] = []
    cluster_importances: list[dict[str, Any]] = []
    membership_rows: list[pd.DataFrame] = []
    cluster_pair_rows: list[pd.DataFrame] = []
    inner_importance_rows: list[pd.DataFrame] = []
    inner_cluster_rows: list[pd.DataFrame] = []
    selection_rows: list[dict[str, Any]] = []
    stable_frequency: list[dict[str, Any]] = []
    representative_frequency: list[dict[str, Any]] = []
    forecast_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    missingness_rows: list[dict[str, Any]] = []
    group_coverage_rows: list[dict[str, Any]] = []
    feature_coverage_rows: list[dict[str, Any]] = []
    representative_candidate_rows: list[pd.DataFrame] = []
    threshold_rows: list[dict[str, Any]] = []
    inner_policy_rows: list[pd.DataFrame] = []
    point_loss_rows: list[dict[str, Any]] = []
    model_configs: dict[str, Any] = {}
    split_records: list[dict[str, Any]] = []
    selection_by_fold: dict[tuple[int, str], tuple[list[str], list[str], dict[str, Any]]] = {}
    target_by_horizon: dict[int, np.ndarray] = {h: _target_from_close(close, h) for h in HORIZONS}
    model_counts = {"ridge_fits": 0, "autogluon_fits": 0, "autogluon_failures": 0}

    for horizon in HORIZONS:
        target = target_by_horizon[horizon]
        folds = _outer_folds(split, horizon, boundary)
        if len(folds) < 3:
            raise ValueError(f"only {len(folds)} eligible outer folds remain for H{horizon}; require three")
        for fold_number, (fold_name, outer_train, outer_valid) in enumerate(folds, 1):
            print(f"Preparing H{horizon} {fold_name}: train={len(outer_train)}, validation={len(outer_valid)}", flush=True)
            _assert_temporal_partition(outer_train, outer_valid, horizon, boundary)
            # Preserve one common validation timestamp set across every ablation.
            usable_rows = x.iloc[outer_valid].notna().any(axis=1).to_numpy()
            eval_rows = outer_valid[usable_rows]
            if len(eval_rows) < 30:
                raise ValueError(f"insufficient common validation coverage for {fold_name} H{horizon}")
            zero_pred = np.zeros(len(eval_rows), float)
            mean_pred = np.full(len(eval_rows), float(np.mean(target[outer_train])))
            inner_folds = _inner_folds(outer_train, horizon)
            split_records.append({"horizon": horizon, "fold": fold_name,
                                  "outer_train_indices": outer_train.tolist(),
                                  "outer_validation_indices": eval_rows.tolist(),
                                  "validation_indices_excluded_by_common_coverage": outer_valid[~usable_rows].tolist(),
                                  "inner_folds": [{"name": name, "fit_indices": fit.tolist(),
                                                   "validation_indices": valid.tolist()}
                                                  for name, fit, valid in inner_folds],
                                  "target_end_max_index": int(eval_rows.max() + horizon),
                                  "target_boundary": boundary,
                                  "horizon_purging_verified": True})
            stable_features, reps, inner_imp, inner_clusters, inner_rep_audit, selection = _inner_selection(
                x, target, outer_train, feature_sets, list(x.columns), horizon, boundary,
                seed=SEED + 1000 * horizon + fold_number,
            )
            selected_policy, policy_scores = _select_missingness_policy(
                x, target, inner_folds, list(x.columns),
            )
            selection["missingness_policy_selected_inner_only"] = selected_policy
            selection["missingness_policy_inner_scores"] = policy_scores.to_dict("records")
            if len(policy_scores):
                policy_scores = policy_scores.assign(horizon=horizon, outer_fold=fold_name)
                inner_policy_rows.append(policy_scores)
            selection_by_fold[(horizon, fold_name)] = (stable_features, reps, selection)
            if len(inner_imp):
                inner_imp = inner_imp.assign(horizon=horizon, outer_fold=fold_name)
                inner_importance_rows.append(inner_imp)
            if len(inner_clusters):
                inner_clusters = inner_clusters.assign(horizon=horizon, outer_fold=fold_name)
                inner_cluster_rows.append(inner_clusters)
            if len(inner_rep_audit):
                inner_rep_audit = inner_rep_audit.assign(horizon=horizon, outer_fold=fold_name)
                representative_candidate_rows.append(inner_rep_audit)
            for feature in list(x.columns):
                selection_rows.append({
                    "horizon": horizon, "outer_fold": fold_name, "original_timeline_index": int(outer_valid[0]),
                    "validation_start_index": int(eval_rows.min()), "validation_end_index": int(eval_rows.max()),
                    "feature": feature, "selected_stable": feature in stable_features,
                    "selected_cluster_representative": feature in reps,
                    "selection_status": selection.get("status", "INSUFFICIENT_EVIDENCE"),
                    "selection_inner_folds": selection.get("inner_fold_count", 0),
                    "selection_frozen_before_outer_prediction": True,
                    "target_boundary": boundary, "horizon": horizon,
                    "target_end_max_index": int(eval_rows.max() + horizon),
                    "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                    "configuration_id": f"nested_v1_h{horizon}_{fold_name}",
                })
                stable_frequency.append({"horizon": horizon, "outer_fold": fold_name,
                                         "feature": feature, "selected": feature in stable_features})
                representative_frequency.append({"horizon": horizon, "outer_fold": fold_name,
                                                 "feature": feature, "selected": feature in reps})
            for name, member_list in groups.items():
                selected_cols = [col for col in member_list if col in x.columns]
                group_coverage_rows.append({"horizon": horizon, "fold": fold_name, "feature_group": name,
                                            "training_rows": len(outer_train), "feature_count": len(selected_cols),
                                            "missing_fraction_training": float(x.loc[outer_train, selected_cols].isna().mean().mean()) if selected_cols else np.nan,
                                            "evaluation_rows_common": len(eval_rows),
                                            "evaluation_missing_fraction": float(x.loc[eval_rows, selected_cols].isna().mean().mean()) if selected_cols else np.nan})
            for feature in x.columns:
                feature_coverage_rows.append({"horizon": horizon, "fold": fold_name, "feature": feature,
                                              "training_rows": len(outer_train),
                                              "valid_training_observations": int(x.loc[outer_train, feature].notna().sum()),
                                              "training_missingness_rate": float(x.loc[outer_train, feature].isna().mean()),
                                              "valid_evaluation_observations": int(x.loc[eval_rows, feature].notna().sum()),
                                              "evaluation_missingness_rate": float(x.loc[eval_rows, feature].isna().mean()),
                                              "feature_group": _group_for_features(list(x.columns)).get(feature, "unknown")})

            cluster_frame, cluster_pairs = _correlation_clusters(x.loc[outer_train, list(x.columns)], groups)
            cluster_frame = cluster_frame.assign(horizon=horizon, fold=fold_name,
                                                 training_start_index=int(outer_train.min()),
                                                 training_end_index=int(outer_train.max()))
            membership_rows.append(cluster_frame)
            if len(cluster_pairs):
                cluster_pairs = cluster_pairs.assign(horizon=horizon, fold=fold_name,
                                                     training_start_index=int(outer_train.min()),
                                                     training_end_index=int(outer_train.max()))
                cluster_pair_rows.append(cluster_pairs)
            for threshold in (0.85, 0.90, 0.95):
                threshold_clusters, _ = _correlation_clusters(
                    x.loc[outer_train, list(x.columns)], groups, threshold=threshold,
                )
                counts = threshold_clusters.groupby("cluster_id").feature.size()
                threshold_rows.append({"horizon": horizon, "fold": fold_name, "threshold": threshold,
                                       "cluster_count": int(counts.size),
                                       "multi_feature_cluster_count": int((counts > 1).sum()),
                                       "largest_cluster_size": int(counts.max()),
                                       "training_rows": len(outer_train)})

            specs = dict(feature_sets)
            specs["cluster_representatives"] = reps
            specs["stable_features"] = stable_features
            # Ridge models all feature configurations on the identical fold timestamps.
            ridge_predictions: dict[str, np.ndarray] = {}
            ridge_states: dict[str, dict[str, Any]] = {}
            for feature_set, columns in specs.items():
                if not columns:
                    continue
                train_x = x.loc[outer_train, columns]
                eval_x = x.loc[eval_rows, columns]
                pred, state = _fit_ridge(train_x, target[outer_train], eval_x)
                ridge_predictions[feature_set] = pred
                ridge_states[feature_set] = state
                model_counts["ridge_fits"] += 1
                actual = target[eval_rows]
                for local, row_index in enumerate(eval_rows):
                    prediction_rows.append({"model": "ridge", "feature_set": feature_set,
                                            "horizon": horizon, "fold": fold_name,
                                            "original_timeline_index": int(row_index),
                                            "target_end_index": int(row_index + horizon),
                                            "observation_date": dates.iloc[row_index].strftime("%Y-%m-%d"),
                                            "actual_return": float(actual[local]),
                                            "predicted_return": float(pred[local]),
                                            "feature_count": len(state["feature_order"]),
                                            "training_rows": len(outer_train),
                                            "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                            "configuration_id": f"nested_v1_h{horizon}_{fold_name}_{feature_set}"})
                zero = np.zeros(len(actual), float)
                forecast_rows.append(_metric_row(actual, pred, zero, model="ridge", feature_set=feature_set,
                                                 horizon=horizon, fold=fold_name,
                                                 train_count=len(outer_train), feature_count=len(state["feature_order"])))

            # Compare complete-case and train-fitted imputation on exactly the
            # same all-feature-complete validation timestamps.
            complete_eval_mask = x.loc[eval_rows, list(x.columns)].notna().all(axis=1).to_numpy()
            complete_eval_rows = eval_rows[complete_eval_mask]
            complete_train_mask = x.loc[outer_train, list(x.columns)].notna().all(axis=1).to_numpy()
            complete_train_rows = outer_train[complete_train_mask]
            complete_prediction = np.array([], dtype=float)
            if len(complete_train_rows) >= 50 and len(complete_eval_rows) >= 20:
                complete_prediction, complete_state = _fit_ridge(
                    x.loc[complete_train_rows, list(x.columns)], target[complete_train_rows],
                    x.loc[complete_eval_rows, list(x.columns)],
                )
                imputed_common = _predict_ridge(ridge_states["all_features"], x.loc[complete_eval_rows, list(x.columns)])
                for policy, pred in (("complete_case", complete_prediction),
                                     ("train_only_median_imputation", imputed_common)):
                    missingness_rows.append({"horizon": horizon, "fold": fold_name, "policy": policy,
                                             "comparison_window": "paired_complete_case_timestamps",
                                             "training_rows": len(complete_train_rows) if policy == "complete_case" else len(outer_train),
                                             "evaluation_rows": len(complete_eval_rows),
                                             "evaluation_retention_fraction": len(complete_eval_rows) / len(eval_rows),
                                             "evaluation_start_index": int(complete_eval_rows.min()),
                                             "evaluation_end_index": int(complete_eval_rows.max()),
                                             **_metric_record(target[complete_eval_rows], pred)})
                cc_pred_by_row = dict(zip(complete_eval_rows.tolist(), complete_prediction.tolist()))
            else:
                cc_pred_by_row = {}
            for policy, rows_for_eval, pred in (
                ("train_only_median_imputation", eval_rows, ridge_predictions["all_features"]),
            ):
                missingness_rows.append({"horizon": horizon, "fold": fold_name, "policy": policy,
                                         "comparison_window": "all_common_validation_timestamps",
                                         "training_rows": len(outer_train), "evaluation_rows": len(rows_for_eval),
                                         "evaluation_retention_fraction": len(rows_for_eval) / len(outer_valid),
                                         "evaluation_start_index": int(rows_for_eval.min()),
                                         "evaluation_end_index": int(rows_for_eval.max()),
                                         **_metric_record(target[rows_for_eval], pred)})
            if selected_policy == "complete_case" and cc_pred_by_row:
                selected_eval_rows = complete_eval_rows
                selected_pred = np.asarray([cc_pred_by_row[index] for index in selected_eval_rows], float)
            else:
                selected_eval_rows, selected_pred = eval_rows, ridge_predictions["all_features"]
            missingness_rows.append({"horizon": horizon, "fold": fold_name,
                                     "policy": f"inner_selected:{selected_policy}",
                                     "comparison_window": "outer_validation_frozen_by_inner_selection",
                                     "training_rows": len(complete_train_rows) if selected_policy == "complete_case" else len(outer_train),
                                     "evaluation_rows": len(selected_eval_rows),
                                     "evaluation_retention_fraction": len(selected_eval_rows) / len(outer_valid),
                                     "evaluation_start_index": int(selected_eval_rows.min()),
                                     "evaluation_end_index": int(selected_eval_rows.max()),
                                     **_metric_record(target[selected_eval_rows], selected_pred)})

            # Fit each AutoGluon feature ablation with an inner chronological
            # tuning tail wholly inside outer training.
            ag_predictions: dict[str, np.ndarray] = {}
            ag_predictors: dict[str, Any] = {}
            if include_autogluon:
                fit_rows, tune_rows = _autogluon_tuning_partition(outer_train, horizon, boundary)
                if len(fit_rows) < 50 or len(tune_rows) < 20:
                    model_configs[f"autogluon:H{horizon}:{fold_name}"] = {"status": "INSUFFICIENT_INNER_TUNING_ROWS"}
                else:
                    if np.any(tune_rows + horizon >= eval_rows.min()):
                        raise ValueError("AutoGluon tuning target overlaps outer validation")
                    for feature_set, columns in specs.items():
                        if not columns:
                            model_configs[f"autogluon:{feature_set}:H{horizon}:{fold_name}"] = {"status": "INSUFFICIENT_FEATURE_SET"}
                            continue
                        model_path = run_dir / "models" / f"autogluon_h{horizon}_{fold_name}_{feature_set}"
                        try:
                            ag_pred, predictor, ag_columns = _fit_autogluon(
                                x.loc[fit_rows, columns], target[fit_rows],
                                x.loc[tune_rows, columns], target[tune_rows],
                                x.loc[eval_rows, columns], model_path, ag_time_limit,
                            )
                            model_counts["autogluon_fits"] += 1
                            ag_predictions[feature_set] = ag_pred
                            model_configs[f"autogluon:{feature_set}:H{horizon}:{fold_name}"] = {
                                "status": "FIT", "model_path": str(model_path.relative_to(run_dir)),
                                "best_model": predictor.model_best, "fit_rows": len(fit_rows),
                                "tuning_rows": len(tune_rows), "evaluation_rows": len(eval_rows),
                                "feature_count_input": len(columns), "feature_count_with_train_data": len(ag_columns),
                                "feature_columns": ag_columns,
                                "tuning_start_index": int(tune_rows.min()),
                                "tuning_end_index": int(tune_rows.max()),
                                "target_end_before_validation": bool(np.all(tune_rows + horizon < eval_rows.min())),
                                "native_missing_value_handling": True,
                                "time_limit_seconds": ag_time_limit,
                            }
                            if feature_set == "all_features":
                                ag_predictors[feature_set] = predictor
                            for local, row_index in enumerate(eval_rows):
                                prediction_rows.append({"model": "autogluon", "feature_set": feature_set,
                                                        "horizon": horizon, "fold": fold_name,
                                                        "original_timeline_index": int(row_index),
                                                        "target_end_index": int(row_index + horizon),
                                                        "observation_date": dates.iloc[row_index].strftime("%Y-%m-%d"),
                                                        "actual_return": float(target[row_index]),
                                                        "predicted_return": float(ag_pred[local]),
                                                        "feature_count": len(ag_columns),
                                                        "training_rows": len(fit_rows),
                                                        "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                                        "configuration_id": f"nested_v1_h{horizon}_{fold_name}_{feature_set}"})
                            forecast_rows.append(_metric_row(target[eval_rows], ag_pred, zero_pred,
                                                             model="autogluon", feature_set=feature_set,
                                                             horizon=horizon, fold=fold_name,
                                                             train_count=len(fit_rows), feature_count=len(ag_columns)))
                        except Exception as exc:
                            model_counts["autogluon_failures"] += 1
                            model_configs[f"autogluon:{feature_set}:H{horizon}:{fold_name}"] = {
                                "status": "FAILED", "error_type": type(exc).__name__, "error": str(exc),
                                "fit_rows": len(fit_rows), "tuning_rows": len(tune_rows),
                                "evaluation_rows": len(eval_rows), "target_end_before_validation": True,
                            }
                            print(f"AutoGluon {feature_set} H{horizon} {fold_name} failed: {type(exc).__name__}: {exc}", flush=True)
                # Native-missing AutoGluon full-model block importance.
                if "all_features" in ag_predictors:
                    predictor = ag_predictors["all_features"]
                    ag_feature_names = model_configs[f"autogluon:all_features:H{horizon}:{fold_name}"]["feature_columns"]
                    ag_validation = x.loc[eval_rows, ag_feature_names]
                    ag_predict = lambda frame, p=predictor: _autogluon_inner_features(p, frame)
                    ag_individual, ag_grouped, ag_point_diffs = _permutation_importance(
                        "autogluon", ag_predict, ag_validation, target[eval_rows], ag_feature_names,
                        cluster_frame, horizon=horizon, fold=fold_name,
                        seed=SEED + 5_000_000 + horizon * 10_000 + fold_number,
                    )
                    feature_group = _group_for_features(list(x.columns))
                    for row in ag_individual:
                        row.update({"feature_group": feature_group.get(row["feature"], "unknown"),
                                    "availability_status": "ASSESSED",
                                    "original_timeline_index": int(eval_rows.min()),
                                    "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                    "configuration_id": f"nested_v1_h{horizon}_{fold_name}_autogluon_all_features"})
                    importances.extend(ag_individual)
                    for feature in set(x.columns) - set(ag_feature_names):
                        importances.append({"feature": feature, "feature_group": feature_group.get(feature, "unknown"),
                                            "model": "autogluon", "horizon": horizon, "fold": fold_name,
                                            "baseline_rmse": _rmse(target[eval_rows], ag_predict(ag_validation)),
                                            "permuted_rmse": np.nan, "delta_rmse": np.nan,
                                            "importance_std": np.nan, "importance_mean": np.nan,
                                            "importance_uncertainty": np.nan, "positive_importance": False,
                                            "importance_rank": np.nan, "permutation_repeats": 0,
                                            "permutation_method": "not evaluated: no finite fit-block observations",
                                            "availability_status": "BLOCKED_BY_AVAILABILITY",
                                            "original_timeline_index": int(eval_rows.min()),
                                            "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                            "configuration_id": f"nested_v1_h{horizon}_{fold_name}_autogluon_all_features"})
                    for row in ag_grouped:
                        row.update({"original_timeline_index": int(eval_rows.min()),
                                    "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                    "configuration_id": f"nested_v1_h{horizon}_{fold_name}_autogluon_all_features"})
                    cluster_importances.extend(ag_grouped)
                    for name, losses in ag_point_diffs.items():
                        for local, row_index in enumerate(eval_rows):
                            point_loss_rows.append({"model": "autogluon", "horizon": horizon,
                                                    "fold": fold_name, "importance_key": name,
                                                    "original_timeline_index": int(row_index),
                                                    "paired_squared_error_delta": float(losses[local])})

                if "all_features" in ag_predictions:
                    native_pred = ag_predictions["all_features"]
                    missingness_rows.append({"horizon": horizon, "fold": fold_name,
                                             "policy": "autogluon_native_missing",
                                             "comparison_window": "all_common_validation_timestamps",
                                             "training_rows": len(fit_rows),
                                             "evaluation_rows": len(eval_rows),
                                             "evaluation_retention_fraction": len(eval_rows) / len(outer_valid),
                                             "evaluation_start_index": int(eval_rows.min()),
                                             "evaluation_end_index": int(eval_rows.max()),
                                             **_metric_record(target[eval_rows], native_pred)})
                    if len(complete_eval_rows) and len(complete_eval_rows) >= 20:
                        common_native = np.asarray([native_pred[np.where(eval_rows == idx)[0][0]] for idx in complete_eval_rows])
                        missingness_rows.append({"horizon": horizon, "fold": fold_name,
                                                 "policy": "autogluon_native_missing",
                                                 "comparison_window": "paired_complete_case_timestamps",
                                                 "training_rows": len(fit_rows),
                                                 "evaluation_rows": len(complete_eval_rows),
                                                 "evaluation_retention_fraction": len(complete_eval_rows) / len(eval_rows),
                                                 "evaluation_start_index": int(complete_eval_rows.min()),
                                                 "evaluation_end_index": int(complete_eval_rows.max()),
                                                 **_metric_record(target[complete_eval_rows], common_native)})

            if complete_train_rows.size:
                missingness_rows.append({"horizon": horizon, "fold": fold_name,
                                         "policy": "complete_case", "comparison_window": "training_coverage",
                                         "training_rows": len(complete_train_rows),
                                         "evaluation_rows": len(complete_eval_rows),
                                         "evaluation_retention_fraction": len(complete_eval_rows) / len(eval_rows) if len(eval_rows) else 0,
                                         "evaluation_start_index": int(complete_eval_rows.min()) if len(complete_eval_rows) else None,
                                         "evaluation_end_index": int(complete_eval_rows.max()) if len(complete_eval_rows) else None,
                                         "earliest_complete_case_index": int(np.flatnonzero(x.notna().all(axis=1).to_numpy())[0]) if x.notna().all(axis=1).any() else None})

            for baseline_name, baseline_pred in (("zero_return", zero_pred), ("historical_mean_return", mean_pred)):
                for local, row_index in enumerate(eval_rows):
                    prediction_rows.append({"model": baseline_name, "feature_set": "all_features",
                                            "horizon": horizon, "fold": fold_name,
                                            "original_timeline_index": int(row_index),
                                            "target_end_index": int(row_index + horizon),
                                            "observation_date": dates.iloc[row_index].strftime("%Y-%m-%d"),
                                            "actual_return": float(target[row_index]),
                                            "predicted_return": float(baseline_pred[local]),
                                            "feature_count": 0, "training_rows": len(outer_train),
                                            "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                            "configuration_id": f"nested_v1_h{horizon}_{fold_name}_{baseline_name}"})
                forecast_rows.append(_metric_row(target[eval_rows], baseline_pred, zero_pred,
                                                 model=baseline_name, feature_set="all_features",
                                                 horizon=horizon, fold=fold_name,
                                                 train_count=len(outer_train), feature_count=0))

            # Individual and joint cluster permutation importance on outer validation.
            ridge_all_state = ridge_states.get("all_features")
            if ridge_all_state:
                ridge_eval = x.loc[eval_rows, ridge_all_state["feature_order"]]
                ridge_predict = lambda frame, state=ridge_all_state: _predict_ridge(state, frame)
                individual, grouped, point_diffs = _permutation_importance(
                    "ridge", ridge_predict, ridge_eval, target[eval_rows],
                    ridge_all_state["feature_order"], cluster_frame, horizon=horizon,
                    fold=fold_name, seed=SEED + horizon * 10_000 + fold_number,
                )
                feature_group = _group_for_features(list(x.columns))
                for row in individual:
                    row.update({"feature_group": feature_group.get(row["feature"], "unknown"),
                                "availability_status": "ASSESSED",
                                "original_timeline_index": int(eval_rows.min()),
                                "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                "configuration_id": f"nested_v1_h{horizon}_{fold_name}_ridge_all_features"})
                importances.extend(individual)
                for feature in set(x.columns) - set(ridge_all_state["feature_order"]):
                    importances.append({"feature": feature, "feature_group": feature_group.get(feature, "unknown"),
                                        "model": "ridge", "horizon": horizon, "fold": fold_name,
                                        "baseline_rmse": _rmse(target[eval_rows], ridge_predict(ridge_eval)),
                                        "permuted_rmse": np.nan, "delta_rmse": np.nan,
                                        "importance_std": np.nan, "importance_mean": np.nan,
                                        "importance_uncertainty": np.nan, "positive_importance": False,
                                        "importance_rank": np.nan, "permutation_repeats": 0,
                                        "permutation_method": "not evaluated: no finite training observations",
                                        "availability_status": "BLOCKED_BY_AVAILABILITY",
                                        "original_timeline_index": int(eval_rows.min()),
                                        "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                        "configuration_id": f"nested_v1_h{horizon}_{fold_name}_ridge_all_features"})
                for row in grouped:
                    row.update({"original_timeline_index": int(eval_rows.min()),
                                "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                "configuration_id": f"nested_v1_h{horizon}_{fold_name}_ridge_all_features"})
                cluster_importances.extend(grouped)
                for name, losses in point_diffs.items():
                    for local, row_index in enumerate(eval_rows):
                        point_loss_rows.append({"model": "ridge", "horizon": horizon, "fold": fold_name,
                                                "importance_key": name, "original_timeline_index": int(row_index),
                                                "paired_squared_error_delta": float(losses[local])})

    # Freeze empirical outputs only after every eligible outer fold is complete.
    predictions = pd.DataFrame(prediction_rows)
    metric_frame = pd.DataFrame(forecast_rows)
    importance_frame = pd.DataFrame(importances)
    cluster_importance_frame = pd.DataFrame(cluster_importances)
    point_loss_frame = pd.DataFrame(point_loss_rows)
    importance_frame, cluster_importance_frame = _attach_importance_uncertainty(
        importance_frame, cluster_importance_frame, point_loss_frame, predictions,
    )
    metric_frame = metric_frame.merge(
        _paired_error_evidence(predictions), on=["horizon", "model", "feature_set", "fold"],
        how="left", validate="one_to_one",
    )
    paired_subsets = _paired_subset_comparison(predictions)
    paired_oof = _paired_oof_comparison(predictions)
    if not paired_subsets.empty:
        metric_frame = metric_frame.merge(
            paired_subsets[["horizon", "model", "feature_set", "fold", "paired_mse_improvement_vs_full",
                            "paired_mse_ci_95_low", "paired_mse_ci_95_high", "p_value_unadjusted", "p_value_holm"]],
            on=["horizon", "model", "feature_set", "fold"], how="left",
        )
    if not metric_frame.empty:
        metric_frame["same_validation_timestamps_within_fold"] = metric_frame.groupby(["horizon", "fold"]).n.transform("nunique").eq(1)
    importance_stability = _feature_importance_stability(importance_frame)
    if not importance_stability.empty:
        for horizon, indexes in importance_stability.groupby("horizon").groups.items():
            p = []
            for idx in indexes:
                feature = importance_stability.loc[idx, "feature"]
                subset = point_loss_frame.loc[(point_loss_frame.model.eq("ridge"))
                                              & point_loss_frame.horizon.eq(horizon)
                                              & point_loss_frame.importance_key.eq(feature)].sort_values(
                                                  ["fold", "original_timeline_index"]
                                              ).paired_squared_error_delta.to_numpy(float)
                if len(subset) < 30:
                    p.append(1.0)
                    continue
                test = block_bootstrap_mean_test(subset, replicates=BOOTSTRAP_REPLICATES,
                                                 seed=SEED + int(horizon) * 1103 + idx)
                p.append(float(test.get("p_value_unadjusted", 1.0)))
            q = holm_adjust(p)
            importance_stability.loc[indexes, "p_value_unadjusted"] = p
            importance_stability.loc[indexes, "p_value_holm"] = q
        # A positive loss increase in two folds is only a candidate; corrected
        # uncertainty is required for the strongest decision class.
        cluster_summary = cluster_importance_frame.loc[cluster_importance_frame.model.eq("ridge")].groupby(
            ["horizon", "members"], as_index=False,
        ).agg(mean_delta_rmse=("delta_rmse", "mean"), positive_fold_count=("positive_importance", "sum"),
              folds_assessed=("fold", "nunique"), importance_std=("delta_rmse", "std")) if len(cluster_importance_frame) else pd.DataFrame()
        stable_cluster_members = set()
        if len(cluster_summary):
            stable_cluster_members = set(cluster_summary.loc[
                cluster_summary.positive_fold_count.ge(2) & cluster_summary.mean_delta_rmse.gt(0), "members"
            ])
        decisions = []
        for row in importance_stability.itertuples():
            positive = row.positive_importance_frequency
            members = next((m for m in stable_cluster_members if row.feature in m.split("|")), None)
            if row.folds_assessed < 3:
                decision = "INSUFFICIENT_EVIDENCE"
            elif positive >= (2 / 3) and row.p_value_holm < 0.05:
                decision = "STABLE_INCREMENTAL_VALUE"
            elif positive >= (2 / 3):
                decision = "POTENTIALLY_USEFUL"
            elif members:
                decision = "REDUNDANT_OR_UNSTABLE"
            elif positive <= (1 / 3):
                decision = "REDUNDANT_OR_UNSTABLE"
            else:
                decision = "INSUFFICIENT_EVIDENCE"
            decisions.append((row.Index, decision, members is not None))
        importance_stability["important_correlated_cluster_with_weak_individual"] = False
        for index, decision, cluster_evidence in decisions:
            importance_stability.loc[index, "research_decision"] = decision
            importance_stability.loc[index, "important_correlated_cluster_with_weak_individual"] = cluster_evidence

    if len(cluster_importance_frame):
        cluster_summary = cluster_importance_frame.loc[cluster_importance_frame.model.eq("ridge")].groupby(
            ["horizon", "members"], as_index=False,
        ).agg(mean_delta_rmse=("delta_rmse", "mean"), median_delta_rmse=("delta_rmse", "median"),
              importance_std=("delta_rmse", "std"), positive_fold_count=("positive_importance", "sum"),
              folds_assessed=("fold", "nunique"), cluster_size=("cluster_size", "max"),
              p_value_holm=("p_value_holm", "min"))
        cluster_summary["research_decision"] = np.select(
            [cluster_summary.positive_fold_count.ge(2) & cluster_summary.mean_delta_rmse.gt(0)
             & cluster_summary.p_value_holm.lt(0.05),
             cluster_summary.positive_fold_count.ge(2) & cluster_summary.mean_delta_rmse.gt(0)],
            ["STABLE_INCREMENTAL_VALUE", "POTENTIALLY_USEFUL"], default="REDUNDANT_OR_UNSTABLE",
        )
        cluster_importance_frame = cluster_importance_frame.merge(
            cluster_summary[["horizon", "members", "research_decision"]],
            on=["horizon", "members"], how="left",
        )
    else:
        cluster_summary = pd.DataFrame()

    aggregate_metrics = metric_frame.groupby(["horizon", "model", "feature_set"], as_index=False).agg(
        folds_assessed=("fold", "nunique"), total_validation_rows=("n", "sum"),
        mean_rmse=("return_rmse", "mean"), median_rmse=("return_rmse", "median"),
        rmse_std_across_folds=("return_rmse", "std"), mean_mae=("return_mae", "mean"),
        mean_forecast_correlation=("forecast_correlation", "mean"),
        mean_directional_accuracy=("directional_accuracy", "mean"),
        mean_always_positive_accuracy=("always_positive_directional_accuracy", "mean"),
        mean_rmse_improvement_vs_zero=("rmse_improvement_vs_zero", "mean"),
        mean_dispersion_ratio=("forecast_to_actual_dispersion_ratio", "mean"),
    ) if len(metric_frame) else pd.DataFrame()

    # The global decision evaluates the predeclared nested selection procedure;
    # outer results are never fed back into any model or feature selection.
    selected_summary = aggregate_metrics.loc[
        aggregate_metrics.model.eq("ridge") & aggregate_metrics.feature_set.eq("stable_features")
    ].set_index("horizon") if len(aggregate_metrics) else pd.DataFrame()
    full_summary = aggregate_metrics.loc[
        aggregate_metrics.model.eq("ridge") & aggregate_metrics.feature_set.eq("all_features")
    ].set_index("horizon") if len(aggregate_metrics) else pd.DataFrame()
    improved_horizons = 0
    if not selected_summary.empty and not full_summary.empty:
        for h in selected_summary.index.intersection(full_summary.index):
            paired = metric_frame.loc[(metric_frame.horizon.eq(h)) & metric_frame.model.eq("ridge")
                                      & metric_frame.feature_set.eq("stable_features")].merge(
                                          metric_frame.loc[(metric_frame.horizon.eq(h)) & metric_frame.model.eq("ridge")
                                                           & metric_frame.feature_set.eq("all_features")],
                                          on=["horizon", "fold"], suffixes=("_selected", "_full"))
            evidence = paired_oof.loc[(paired_oof.horizon.eq(h)) & paired_oof.model.eq("ridge")
                                      & paired_oof.feature_set.eq("stable_features")]
            selected_fold_rows = metric_frame.loc[(metric_frame.horizon.eq(h)) & metric_frame.model.eq("ridge")
                                                  & metric_frame.feature_set.eq("stable_features")]
            if (len(paired) == 3 and (paired.return_rmse_selected < paired.return_rmse_full).sum() >= 2
                    and selected_fold_rows.rmse_improvement_vs_zero.gt(0).sum() >= 2
                    and len(evidence) == 1 and evidence.iloc[0].paired_mse_ci_95_low > 0):
                improved_horizons += 1
    global_decision = ("FEATURE_SUBSET_IMPROVES_FORECASTING" if improved_horizons >= 2 else
                       "MIXED_OR_INCONCLUSIVE" if improved_horizons == 1 else
                       "NO_DEMONSTRATED_IMPROVEMENT" if all(len(_outer_folds(split, h, boundary)) == 3 for h in HORIZONS) and model_counts["ridge_fits"] else
                       "BLOCKED_BY_VALIDATION")

    predictions.to_csv(run_dir / "outer_predictions.csv", index=False, float_format="%.17g")
    importance_frame.to_csv(run_dir / "feature_importance_by_fold.csv", index=False, float_format="%.17g")
    cluster_importance_frame.to_csv(run_dir / "cluster_importance_by_fold.csv", index=False, float_format="%.17g")
    importance_stability.to_csv(run_dir / "feature_importance_stability.csv", index=False, float_format="%.17g")
    membership_frame = pd.concat(membership_rows, ignore_index=True)
    (pd.concat(cluster_pair_rows, ignore_index=True) if cluster_pair_rows else pd.DataFrame()).to_csv(
        run_dir / "cluster_pairwise_support.csv", index=False,
    )
    metric_frame.to_csv(run_dir / "forecast_metrics_by_fold.csv", index=False, float_format="%.17g")
    paired_summary = (paired_subsets.groupby(["horizon", "model", "feature_set"], as_index=False).agg(
        paired_folds=("fold", "nunique"), mean_paired_mse_improvement_vs_full=("paired_mse_improvement_vs_full", "mean"),
        folds_better_than_full=("paired_mse_improvement_vs_full", lambda values: int((values > 0).sum())),
        minimum_holm_p_value=("p_value_holm", "min"),
    ) if len(paired_subsets) else pd.DataFrame())
    subset_comparison = aggregate_metrics.merge(paired_summary, on=["horizon", "model", "feature_set"], how="left")
    if len(paired_oof):
        subset_comparison = subset_comparison.merge(
            paired_oof[["horizon", "model", "feature_set", "paired_oof_rows", "paired_mse_improvement_vs_full",
                        "paired_mse_ci_95_low", "paired_mse_ci_95_high", "p_value_unadjusted", "p_value_holm"]],
            on=["horizon", "model", "feature_set"], how="left",
        )
    subset_comparison.to_csv(run_dir / "feature_subset_oof_comparison.csv", index=False, float_format="%.17g")
    aggregate_metrics.to_csv(run_dir / "feature_group_ablation.csv", index=False, float_format="%.17g")
    (pd.concat(inner_policy_rows, ignore_index=True) if inner_policy_rows else pd.DataFrame()).to_csv(
        run_dir / "missingness_policy_inner_selection.csv", index=False,
    )
    pd.DataFrame(missingness_rows).to_csv(run_dir / "missingness_policy_comparison.csv", index=False, float_format="%.17g")
    pd.DataFrame(group_coverage_rows).to_csv(run_dir / "missingness_group_coverage.csv", index=False, float_format="%.17g")
    pd.DataFrame(selection_rows).to_csv(run_dir / "feature_selection_audit.csv", index=False)
    stable_frequency_frame = (pd.DataFrame(stable_frequency).groupby(["horizon", "feature"], as_index=False)
                              .agg(selection_count=("selected", "sum"), selection_frequency=("selected", "mean"),
                                   folds_assessed=("selected", "count")))
    representative_frequency_frame = (pd.DataFrame(representative_frequency).groupby(["horizon", "feature"], as_index=False)
                                      .agg(representative_count=("selected", "sum"), representative_frequency=("selected", "mean"),
                                           folds_assessed=("selected", "count")))
    stable_frequency_frame.to_csv(run_dir / "stable_feature_selection_frequency.csv", index=False, float_format="%.17g")
    representative_frequency_frame.to_csv(run_dir / "feature_selection_frequency.csv", index=False, float_format="%.17g")
    (pd.concat(inner_importance_rows, ignore_index=True) if inner_importance_rows else pd.DataFrame()).to_csv(
        run_dir / "inner_feature_importance_by_fold.csv", index=False, float_format="%.17g",
    )
    (pd.concat(inner_cluster_rows, ignore_index=True) if inner_cluster_rows else pd.DataFrame()).to_csv(
        run_dir / "inner_cluster_membership.csv", index=False,
    )
    (pd.concat(representative_candidate_rows, ignore_index=True) if representative_candidate_rows else pd.DataFrame()).to_csv(
        run_dir / "feature_representative_candidates.csv", index=False,
    )
    pd.DataFrame(feature_coverage_rows).to_csv(run_dir / "feature_missingness_by_fold.csv", index=False, float_format="%.17g")
    pd.DataFrame(threshold_rows).to_csv(run_dir / "cluster_threshold_sensitivity.csv", index=False)
    cluster_summary.to_csv(run_dir / "cluster_importance_stability.csv", index=False, float_format="%.17g")
    paired_subsets.to_csv(run_dir / "paired_subset_comparisons.csv", index=False, float_format="%.17g")
    _cluster_fold_stability(membership_frame).to_csv(run_dir / "cluster_stability_across_folds.csv", index=False, float_format="%.17g")
    prediction_correlation_frame = _prediction_correlation(predictions)
    prediction_correlation_frame.to_csv(run_dir / "forecast_correlation_by_feature_set.csv", index=False, float_format="%.17g")
    final_training_rows = np.asarray(split["final_development_split"]["train_row_indices"], dtype=int)
    distribution_shift = _missingness_distribution_shift(x, final_training_rows, groups)
    distribution_shift.to_csv(run_dir / "missingness_distribution_shift.csv", index=False, float_format="%.17g")
    membership_frame.to_csv(run_dir / "feature_cluster_membership.csv", index=False)
    figure_files = _write_figures(
        run_dir, importance_frame, cluster_summary, aggregate_metrics,
        aggregate_metrics, pd.DataFrame(missingness_rows), importance_stability,
        stable_frequency_frame, membership_frame, split_records,
    )
    (run_dir / "nested_split_manifest.json").write_text(json.dumps({
        "canonical_timeline_boundary": boundary,
        "strict_rule": "origin_index + horizon < boundary",
        "horizons": list(HORIZONS), "folds": split_records,
        "holdout_rows_loaded_for_modeling": 0,
        "target_construction": "log(close[t+h] / close[t]) from original timeline close values",
        "preprocessing": "Ridge median and standardization fitted on each model's training rows; AutoGluon native missing-value support",
        "cluster_estimator": "training-only Pearson; average linkage on 1-abs(r); cut at 0.10",
        "cluster_undefined_policy": "pair estimates require at least 30 training pairs; undefined edges get max dissimilarity and therefore cannot create a >=0.90 correlated cluster",
        "feature_selection": "inner-fold block-permutation importance; candidate sizes selected by one-standard-error rule; then frozen before outer prediction",
        "models": model_configs,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    complete_train_count = int(x.loc[final_training_rows].notna().all(axis=1).sum())
    first_complete_train = int(final_training_rows[np.flatnonzero(x.loc[final_training_rows].notna().all(axis=1).to_numpy())[0]]) if complete_train_count else None
    dataset_wide_complete_count = 1406  # Existing saved model-run count; retained as context, never used for selection.
    ridge_rows = aggregate_metrics.loc[aggregate_metrics.model.eq("ridge")]
    group_report = ridge_rows.loc[ridge_rows.feature_set.isin([
        "gold_only", "gold_silver", "gold_market", "gold_macro_cot", "all_features",
        "cluster_representatives", "stable_features",
    ])]
    top_importance = importance_stability.sort_values(
        ["positive_importance_frequency", "mean_importance"], ascending=[False, False],
    ).groupby("horizon", sort=True).head(5)
    decisions_summary = (importance_stability.groupby(["horizon", "research_decision"]).size().unstack(fill_value=0)
                         if len(importance_stability) else pd.DataFrame())
    mean_rmse_table = group_report.pivot_table(index="feature_set", columns="horizon", values="mean_rmse")
    metric_lines = ["| Feature set | H1 RMSE | H5 RMSE | H20 RMSE |", "|---|---:|---:|---:|"]
    for feature_set, row in mean_rmse_table.iterrows():
        vals = [f"{row.get(h, np.nan):.6f}" if pd.notna(row.get(h, np.nan)) else "n/a" for h in HORIZONS]
        metric_lines.append(f"| `{feature_set}` | " + " | ".join(vals) + " |")
    metric_table = "\n".join(metric_lines)
    top_lines = []
    for h in HORIZONS:
        part = top_importance.loc[top_importance.horizon.eq(h)]
        top_lines.append(f"### H{h}\n" + ("\n".join(
            f"- `{r.feature}`: mean ΔRMSE={r.mean_importance:.6g}, positive in {r.positive_importance_frequency:.0%} of folds, decision `{r.research_decision}`."
            for r in part.itertuples()
        ) or "- No importance estimates were available."))
    top_text = "\n\n".join(top_lines)
    decisions_text = decisions_summary.to_markdown() if len(decisions_summary) else "No feature decisions were available."
    stable_sizes = stable_frequency_frame.groupby("horizon").apply(
        lambda part: int(part.selection_count.sum()), include_groups=False,
    ).to_dict()
    cluster_stability = pd.read_csv(run_dir / "cluster_stability_across_folds.csv")
    mean_cluster_jaccard = cluster_stability.groupby("horizon").jaccard_co_cluster_stability.mean().to_dict() if len(cluster_stability) else {}
    inner_policy = pd.concat(inner_policy_rows, ignore_index=True) if inner_policy_rows else pd.DataFrame()
    chosen_policy_counts = (inner_policy.groupby("policy").size().to_dict() if len(inner_policy) else {})
    missing_summary = pd.DataFrame(missingness_rows)
    policy_performance = (missing_summary.loc[missing_summary.comparison_window.eq("paired_complete_case_timestamps")]
                          .groupby(["horizon", "policy"]).return_rmse.mean().unstack()
                          if len(missing_summary) else pd.DataFrame())
    missing_lines = ["| Horizon | " + " | ".join(f"{c}" for c in policy_performance.columns) + " |",
                     "|---|" + "|".join("---:" for _ in policy_performance.columns) + "|"]
    for horizon, row in policy_performance.iterrows():
        missing_lines.append(f"| H{horizon} | " + " | ".join(
            f"{row[c]:.6f}" if pd.notna(row[c]) else "n/a" for c in policy_performance.columns
        ) + " |")
    missing_table = "\n".join(missing_lines) if len(policy_performance) else "No paired policy metrics were available."
    failed_ag = sum(1 for key, value in model_configs.items() if key.startswith("autogluon:") and value.get("status") == "FAILED")
    fitted_ag = sum(1 for key, value in model_configs.items() if key.startswith("autogluon:") and value.get("status") == "FIT")
    report = f"""# Leakage-safe Gold feature importance research

## Research design and leakage audit

This run uses the canonical dataset timeline and the frozen development boundary at original row **{boundary}**. Every target is constructed as `log(close[t+h] / close[t])`, and every training or validation example must satisfy `t + h < {boundary}`. The 3 outer validation folds are chronological; each fold's model selection, missingness-policy comparison, representative choice, and stable-subset construction use only nested inner folds. Outer validation predictions are generated only after those choices are frozen. Validation timestamps are common across all feature-set ablations within each horizon/fold. No evaluation-period outcome was read for this analysis.

Horizon-aware purging requires `training_origin + h < later_validation_start`. The frozen H1 fold boundaries are reconstructed on the original row IDs for H1/H5/H20; row 2,063 is excluded whenever its target would reach row 2,064. Features are lagged/past-looking by dataset contract, so no extra look-ahead feature window purge is applied. Source publication and bar-completion times remain unverified, so temporal labels do not establish point-in-time availability.

Correlations and clusters are re-estimated inside each fold's training rows using pairwise Pearson estimates with at least 30 paired observations. Average linkage uses distance `1 - abs(r)` and a 0.10 cut. Unsupported/undefined pair edges are assigned maximum distance so they cannot create a high-correlation cluster; constants/unsupported features remain singletons. Cluster membership is descriptive: no feature is removed solely due to correlation. The prior phase-one matrix was checked for feature identity and fingerprinted as reference only; it did not supply fold membership or selection decisions.

The stable feature selector computes synchronized contiguous-block permutation ΔRMSE inside two expanding inner folds, ranks features by positive-importance frequency and mean ΔRMSE, and evaluates candidate subset sizes {5, 10, 20, 30} with a one-standard-error rule. Features with positive importance in both inner folds form the preferred ordering; an explicitly flagged inner-rank fallback is used if none qualify. AutoGluon receives an additional chronological tuning tail wholly inside outer training. Ridge alpha is fixed at 10 before evaluation. Ridge medians/scalers are fitted only on its training rows; AutoGluon uses its native missing-value support. Permutation shuffles move contiguous blocks together; cluster perturbations synchronize all member columns.

## Coverage and missingness

The saved dataset has 2,580 observations and the existing complete-case model artifact reports 1,406 eligible rows. In this development-only analysis, {len(final_training_rows):,} pre-boundary training rows contain {complete_train_count:,} all-feature complete cases ({complete_train_count / len(final_training_rows):.1%}); the earliest complete development row is {dates.iloc[first_complete_train].strftime('%Y-%m-%d') if first_complete_train is not None else 'unavailable'}. No holdout rows contribute to that development count. `feature_missingness_by_fold.csv` and `missingness_group_coverage.csv` report fold-specific availability. `missingness_distribution_shift.csv` compares observed feature values in the complete-case subset with the development training sample and labels the difference as descriptive.

Inner-fold missingness policy choices: `{json.dumps(chosen_policy_counts, sort_keys=True)}`. On paired complete-case validation timestamps, model RMSE is:

{missing_table}

The complete-case policy retains only the common no-missing timestamps; train-only median imputation and AutoGluon native missing handling retain the common nonempty feature rows. Increased coverage is not treated as a prediction gain. The AutoGluon comparison uses native missing values and purged fit/tuning blocks, but its fit status must be checked in `nested_split_manifest.json` ({fitted_ag} fits, {failed_ag} failures).

## Forecast results

The primary metrics are return RMSE/MAE, forecast correlation, and improvement over zero return. Secondary metrics include directional accuracy versus always-positive, prediction bias, forecast dispersion, and prediction standard deviation. Each fold and aggregated OOF result is in `forecast_metrics_by_fold.csv` and `feature_subset_oof_comparison.csv`. Paired subset differences use identical timestamps and circular moving-block bootstrap intervals; Holm-adjusted p-values are included. These estimates assess the predeclared selection procedure and were not used to revise it.

### Ridge mean outer-fold RMSE

{metric_table}

Global research classification: **`{global_decision}`**. A reduced stable subset is classified as improving only if it beats the full feature set on at least two of three folds, beats zero-return on at least two folds, and its pooled paired OOF MSE-improvement interval versus all features is above zero in at least two horizons. Otherwise the evidence is mixed or shows no demonstrated improvement; outer results are not reused to choose a new subset.

## Feature and cluster importance

Individual and cluster ΔRMSE is defined as permuted RMSE minus baseline RMSE; positive values mean forecast loss worsened after perturbation. `feature_importance_by_fold.csv` reports both Ridge and AutoGluon all-feature importance when available, including repeated-block uncertainty, rank, and Holm-adjusted paired loss tests. `cluster_importance_by_fold.csv` moves correlated members together. Time-series dependence makes any permutation approximation imperfect; neither individual nor grouped importance is causal evidence.

{top_text}

Feature decisions require all three outer folds for `STABLE_INCREMENTAL_VALUE` and multiplicity-adjusted paired evidence; positive means alone receive at most `POTENTIALLY_USEFUL`. A weak individual feature inside a jointly useful cluster is explicitly flagged rather than interpreted as removable. Decision counts by horizon:

{decisions_text}

Fold-to-fold cluster stability is summarized with Jaccard overlap of co-clustered feature pairs (`cluster_stability_across_folds.csv`); mean Jaccard by horizon: `{json.dumps({str(k): round(v, 3) for k, v in mean_cluster_jaccard.items()}, sort_keys=True)}`. Threshold sensitivity at 0.85/0.90/0.95 is recorded in `cluster_threshold_sensitivity.csv`.

## Interpretation and next experiment

The outer folds evaluate a nested feature-selection procedure, not a final untouched test. The inspected evaluation period beginning at row 2,064 remains excluded. Previous model runs may have inspected that period; this run does not load their forecasts or importance results. Any promising subset should next be frozen and assessed prospectively or on a genuinely untouched future sample. This research is exploratory: source timing/rights are not independently verified and no result establishes executable trading value.

## Reproducibility

- Dataset fingerprint and development-prefix fingerprint, code version/hash, exact feature definitions, split indices, selection records, model configurations, and artifact hashes are recorded in `manifest.json` and `nested_split_manifest.json`.
- Random seed: {SEED}; individual/group permutations: {PERMUTATION_REPEATS} synchronized block repeats; block length: {BLOCK_LENGTH}; dependence-aware bootstrap replicates: {BOOTSTRAP_REPLICATES}.
- AutoGluon time limit per configuration: {ag_time_limit} seconds; model preset: `medium_quality_faster_train`; Ridge alpha: 10.
- All 12 required figures are exported as PNG (300 DPI), SVG, and PDF. Figure data are drawn from the CSV artifacts in this run.
"""
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    code_path = Path(__file__).resolve()
    repo = code_path.parents[3]
    try:
        git_version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    except (subprocess.CalledProcessError, OSError):
        git_version = "unavailable"
    development_fingerprint = hashlib.sha256(pd.util.hash_pandas_object(x, index=False).values.tobytes()).hexdigest()
    input_paths = [dataset_dir / "X.csv", dataset_dir / "metadata.csv", dataset_dir / "contract.json",
                   split_path, correlation_dir / "correlation_matrix.csv", correlation_dir / "feature_clusters.csv",
                   code_path]
    files_to_hash = sorted(path for path in run_dir.rglob("*") if path.is_file() and path.name != "manifest.json")
    manifest = {
        **native_benchmark_metadata(),
        "analysis": "nested_gold_feature_importance", "global_research_decision": global_decision,

        "dataset_path": str(dataset_dir), "dataset_fingerprint_sha256": _digest(dataset_dir / "X.csv"),
        "development_prefix_fingerprint_sha256": development_fingerprint,
        "input_sha256": {str(path): _digest(path) for path in input_paths},
        "output_sha256": {str(path.relative_to(run_dir)): _digest(path) for path in files_to_hash},
        "sample_window": {"development_boundary_exclusive": boundary,
                          "training_start": dates.iloc[int(final_training_rows.min())].strftime("%Y-%m-%d"),
                          "training_end": dates.iloc[int(final_training_rows.max())].strftime("%Y-%m-%d"),
                          "training_rows": int(len(final_training_rows)),
                          "complete_case_training_rows": complete_train_count,
                          "outer_fold_count_by_horizon": {str(h): len(_outer_folds(split, h, boundary)) for h in HORIZONS}},
        "strict_temporal_rule": "origin_index + horizon < 2064; original canonical timeline indices retained",
        "holdout_rows_used_for_selection_or_modeling": 0,
        "feature_definitions": {"candidate_columns": list(x.columns), "feature_sets": feature_sets,
                                "provenance_groups": groups},
        "experiment_configuration": {"horizons": list(HORIZONS), "outer_folds": 3,
                                      "inner_folds": 2, "selection_rule": "positive permutation importance in all inner folds; one-standard-error candidate size",
                                      "correlation_threshold": CORRELATION_THRESHOLD,
                                      "correlation_minimum_pair_count": 30,
                                      "distance": "1 - abs(Pearson r)", "linkage": "average",
                                      "undefined_correlation_policy": "maximum dissimilarity; singleton at high-correlation cut",
                                      "permutation_method": "synchronized contiguous block permutation",
                                      "permutation_repeats": PERMUTATION_REPEATS,
                                      "block_length": BLOCK_LENGTH,
                                      "ridge_alpha": 10, "autogluon_included": include_autogluon,
                                      "autogluon_time_limit_seconds": ag_time_limit,
                                      "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                                      "seed": SEED},
        "code_version": {"git_commit": git_version, "module_sha256": _digest(code_path)},
        "runtime": {"python": __import__("platform").python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "phase_one_reference_hashes_not_used_for_fold_selection": reference_hashes,
        "fit_counts": model_counts, "figure_files": figure_files,
        "validation_status": {"all_outer_rows_within_boundary": True,
                              "all_training_target_windows_purged": True,
                              "features_frozen_before_outer_prediction": True,
                              "same_evaluation_rows_across_feature_sets": True},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--correlation-reference", type=Path, default=CORRELATION_RUN)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--skip-autogluon", action="store_true")
    parser.add_argument("--autogluon-time-limit", type=int, default=15)
    args = parser.parse_args()
    if args.autogluon_time_limit < 1:
        parser.error("--autogluon-time-limit must be positive")
    path = run_research(args.dataset, args.correlation_reference, args.output,

                        include_autogluon=not args.skip_autogluon,
                        ag_time_limit=args.autogluon_time_limit)
    print(path)


if __name__ == "__main__":
    main()
