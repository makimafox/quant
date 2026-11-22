"""Feature grouping and correlation statistics for Gold feature research."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from quant.features.gold import (
    GOLD_COT_FEATURES,
    GOLD_CROSS_ASSET_FEATURES,
    GOLD_INTERACTION_FEATURES,
    GOLD_MACRO_FEATURES,
    GOLD_PRICE_FEATURES,
    GOLD_RISK_FEATURES,
)

HIGH_CORRELATION_THRESHOLD = 0.90
MIN_PAIR_OBSERVATIONS = 30
NEAR_CONSTANT_DOMINANCE = 0.99


def _feature_groups(columns: list[str]) -> dict[str, list[str]]:
    """Map features from their builder definitions and explicit semantic tuples."""
    silver_builder = [name for name in columns if name.startswith("silver_")]
    market_builder = [name for name in columns if name.startswith("market_")]
    gold_price = list(GOLD_PRICE_FEATURES + GOLD_RISK_FEATURES)
    gold_silver = [name for name in GOLD_CROSS_ASSET_FEATURES if "silver" in name]
    gold_market = [
        name
        for name in GOLD_CROSS_ASSET_FEATURES
        if name not in gold_silver
        and name
        not in {
            "gold_gold_minus_sp500_momentum20_lagged",
        }
    ]
    interactions = list(GOLD_INTERACTION_FEATURES) + [
        "gold_gold_minus_sp500_momentum20_lagged"
    ]
    groups = {
        "Gold": [*gold_price],
        "Silver": [*silver_builder, *gold_silver],
        "Market": [*market_builder, *gold_market],
        "Macro/COT": list(GOLD_MACRO_FEATURES + GOLD_COT_FEATURES),
        "Interactions": interactions,
    }
    groups = {
        name: [col for col in cols if col in columns] for name, cols in groups.items()
    }
    declared = [col for cols in groups.values() for col in cols]
    missing = sorted(set(columns) - set(declared))
    repeated = sorted({col for col in declared if declared.count(col) > 1})
    if missing or repeated:
        raise ValueError(
            f"feature provenance mapping incomplete; missing={missing}, repeated={repeated}"
        )
    return groups


def _correlations(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    values = frame.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    corr = values.corr(method="pearson", min_periods=2)
    counts = values.notna().astype(np.int32).T @ values.notna().astype(np.int32)
    counts = pd.DataFrame(counts, index=values.columns, columns=values.columns)
    stats = pd.DataFrame(
        {
            "feature": values.columns,
            "valid_observations": values.notna().sum().to_numpy(),
            "missing_observations": values.isna().sum().to_numpy(),
            "missingness_rate": values.isna().mean().to_numpy(),
            "unique_values": values.nunique(dropna=True).to_numpy(),
            "standard_deviation": values.std(ddof=1).to_numpy(),
            "most_common_share": [
                (v.value_counts(normalize=True).iloc[0] if v.notna().any() else np.nan)
                for _, v in values.items()
            ],
        }
    )
    stats["constant"] = (stats["unique_values"] <= 1) | stats[
        "standard_deviation"
    ].fillna(0).eq(0)
    stats["near_constant"] = (~stats["constant"]) & stats["most_common_share"].ge(
        NEAR_CONSTANT_DOMINANCE
    )
    stats["insufficient_sample_coverage"] = stats["valid_observations"].lt(
        MIN_PAIR_OBSERVATIONS
    )
    return corr, counts, stats


def _cluster(corr: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average linkage on 1-|r|; undefined pairs get maximum distance 1."""
    matrix = corr.to_numpy(dtype=float)
    distance = np.where(np.isfinite(matrix), 1 - np.abs(matrix), 1.0)
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0.0)
    if (
        not np.isfinite(distance).all()
        or not np.allclose(distance, distance.T)
        or not np.allclose(np.diag(distance), 0)
    ):
        raise ValueError(
            "correlation-derived distance matrix failed symmetry/finite/diagonal validation"
        )
    tree = linkage(
        squareform(distance, checks=True), method="average", optimal_ordering=True
    )
    return distance, tree, leaves_list(tree)


def _correlation_clusters(
    train: pd.DataFrame,
    groups: dict[str, list[str]],
    *,
    threshold: float = HIGH_CORRELATION_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate fold-local correlations, retaining unsupported pairs as singletons."""
    from scipy.cluster.hierarchy import fcluster

    values = train.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    corr = values.corr(method="pearson", min_periods=30)
    _, tree, _ = _cluster(corr)
    labels = fcluster(tree, t=1 - threshold, criterion="distance")
    group_for = {
        feature: group for group, features in groups.items() for feature in features
    }
    records, pair_records = [], []
    for feature, label in zip(values.columns, labels):
        members = [values.columns[i] for i in range(len(labels)) if labels[i] == label]
        pair_corr = []
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                r = corr.loc[a, b]
                if pd.notna(r):
                    pair_corr.append(abs(float(r)))
                    pair_records.append(
                        {
                            "feature_a": a,
                            "feature_b": b,
                            "pearson_correlation": float(r),
                            "absolute_correlation": abs(float(r)),
                            "valid_paired_observations": int(
                                values[[a, b]].dropna().shape[0]
                            ),
                            "cluster_id": int(label),
                        }
                    )
        records.append(
            {
                "feature": feature,
                "cluster_id": int(label),
                "cluster_size": len(members),
                "cluster_members": "|".join(members),
                "feature_group": group_for.get(feature, "unknown"),
                "training_observations": int(values[feature].notna().sum()),
                "mean_absolute_correlation_with_cluster": float(np.mean(pair_corr))
                if pair_corr
                else np.nan,
                "minimum_cluster_pair_observations": min(
                    [
                        int(values[[a, b]].dropna().shape[0])
                        for i, a in enumerate(members)
                        for b in members[i + 1 :]
                    ],
                    default=int(values[feature].notna().sum()),
                ),
            }
        )
    return pd.DataFrame(records), pd.DataFrame(pair_records)


def _pair_table(
    corr: pd.DataFrame,
    counts: pd.DataFrame,
    groups: dict[str, list[str]],
    threshold: float | None = HIGH_CORRELATION_THRESHOLD,
) -> pd.DataFrame:
    group_for = {
        feature: group for group, features in groups.items() for feature in features
    }
    records: list[dict[str, Any]] = []
    columns = list(corr.columns)
    for i, left in enumerate(columns):
        for right in columns[i + 1 :]:
            value = corr.loc[left, right]
            if pd.notna(value) and (threshold is None or abs(value) >= threshold):
                records.append(
                    {
                        "feature_a": left,
                        "feature_b": right,
                        "pearson_correlation": float(value),
                        "absolute_correlation": abs(float(value)),
                        "valid_paired_observations": int(counts.loc[left, right]),
                        "feature_group_a": group_for[left],
                        "feature_group_b": group_for[right],
                    }
                )
    return (
        pd.DataFrame(
            records,
            columns=[
                "feature_a",
                "feature_b",
                "pearson_correlation",
                "absolute_correlation",
                "valid_paired_observations",
                "feature_group_a",
                "feature_group_b",
            ],
        )
        .sort_values(
            ["absolute_correlation", "feature_a", "feature_b"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )


def _group_summary(
    corr: pd.DataFrame, groups: dict[str, list[str]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = list(groups)
    values = pd.DataFrame(np.nan, index=names, columns=names)
    counts = pd.DataFrame(0, index=names, columns=names, dtype=int)
    for i, left_group in enumerate(names):
        for j in range(i, len(names)):
            right_group = names[j]
            lefts, rights = groups[left_group], groups[right_group]
            samples = []
            for a in lefts:
                for b in rights:
                    if left_group == right_group and a == b:
                        continue
                    # Count unordered within-group pairs once; cross-group cells are unique by group.
                    if left_group == right_group and b <= a:
                        continue
                    value = corr.loc[a, b]
                    if pd.notna(value):
                        samples.append(abs(float(value)))
            if samples:
                values.loc[left_group, right_group] = float(np.mean(samples))
                values.loc[right_group, left_group] = float(np.mean(samples))
                counts.loc[left_group, right_group] = len(samples)
                counts.loc[right_group, left_group] = len(samples)
    return values, counts
