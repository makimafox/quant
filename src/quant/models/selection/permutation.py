"""Synchronized block permutation for nested feature-importance research."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quant.models.selection.evidence import _rmse

PERMUTATION_REPEATS = 5
BLOCK_LENGTH = 20


def _block_order(length: int, block_length: int, seed: int) -> np.ndarray:
    chunks = [
        np.arange(start, min(start + block_length, length))
        for start in range(0, length, block_length)
    ]
    order = np.random.default_rng(seed).permutation(len(chunks))
    return np.concatenate([chunks[int(index)] for index in order])


def _permute_columns(
    frame: pd.DataFrame, columns: list[str], *, seed: int
) -> pd.DataFrame:
    """Synchronized contiguous-block permutation preserves within-block dependence."""
    result = frame.copy()
    order = _block_order(len(frame), BLOCK_LENGTH, seed)
    result.loc[:, columns] = frame.iloc[order][columns].to_numpy()
    return result


def _permutation_importance(
    model_name: str,
    predict_fn: Any,
    validation: pd.DataFrame,
    actual: np.ndarray,
    feature_names: list[str],
    clusters: pd.DataFrame,
    *,
    horizon: int,
    fold: str,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    baseline_prediction = np.asarray(predict_fn(validation), float)
    baseline_rmse = _rmse(actual, baseline_prediction)
    individual, grouped, point_diffs = [], [], {}
    for feature_index, feature in enumerate(feature_names):
        deltas, point_losses, permuted = [], [], []
        for repeat in range(PERMUTATION_REPEATS):
            changed = _permute_columns(
                validation, [feature], seed=seed + feature_index * 1009 + repeat
            )
            prediction = np.asarray(predict_fn(changed), float)
            permuted.append(_rmse(actual, prediction))
            deltas.append(permuted[-1] - baseline_rmse)
            point_losses.append(
                (prediction - actual) ** 2 - (baseline_prediction - actual) ** 2
            )
        individual.append(
            {
                "feature": feature,
                "model": model_name,
                "horizon": horizon,
                "fold": fold,
                "baseline_rmse": baseline_rmse,
                "permuted_rmse": float(np.mean(permuted)),
                "delta_rmse": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas, ddof=1)),
                "importance_mean": float(np.mean(deltas)),
                "importance_uncertainty": float(np.std(deltas, ddof=1)),
                "positive_importance": bool(np.mean(deltas) > 0),
                "permutation_repeats": PERMUTATION_REPEATS,
                "permutation_method": f"synchronized contiguous blocks, length={BLOCK_LENGTH}",
            }
        )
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
            changed = _permute_columns(
                validation, members, seed=seed + int(cluster_id) * 65537 + repeat
            )
            prediction = np.asarray(predict_fn(changed), float)
            permuted.append(_rmse(actual, prediction))
            deltas.append(permuted[-1] - baseline_rmse)
            point_losses.append(
                (prediction - actual) ** 2 - (baseline_prediction - actual) ** 2
            )
        signature = "cluster::" + "|".join(sorted(members))
        point_diffs[signature] = np.mean(np.stack(point_losses), axis=0)
        grouped.append(
            {
                "cluster_id": int(cluster_id),
                "members": "|".join(members),
                "cluster_size": len(members),
                "model": model_name,
                "horizon": horizon,
                "fold": fold,
                "baseline_rmse": baseline_rmse,
                "permuted_rmse": float(np.mean(permuted)),
                "delta_rmse": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas, ddof=1)),
                "importance_uncertainty": float(np.std(deltas, ddof=1)),
                "positive_importance": bool(np.mean(deltas) > 0),
                "permutation_repeats": PERMUTATION_REPEATS,
                "permutation_method": f"synchronized contiguous blocks, length={BLOCK_LENGTH}",
            }
        )
    return individual, grouped, point_diffs
