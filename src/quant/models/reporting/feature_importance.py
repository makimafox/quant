"""Figures and derived diagnostic tables for feature-importance runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save_figure(fig: plt.Figure, output: Path, stem: str) -> list[str]:
    files = []
    for extension in ("png", "svg", "pdf"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=300 if extension == "png" else None, bbox_inches="tight")
        files.append(path.name)
    plt.close(fig)
    return files


def _plot_heatmap(
    matrix: pd.DataFrame,
    title: str,
    *,
    cmap: str = "vlag",
    center: float | None = 0,
    figsize: tuple[float, float] = (12, 10),
    cbar: str = "Value",
) -> plt.Figure:
    import seaborn as sns

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=cmap,
        center=center,
        mask=matrix.isna(),
        cbar_kws={"label": cbar},
        xticklabels=True,
        yticklabels=True,
    )
    ax.set_title(title, pad=14)
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelrotation=0, labelsize=7)
    fig.tight_layout()
    return fig


def _write_figures(
    run_dir: Path,
    importance: pd.DataFrame,
    cluster_stability: pd.DataFrame,
    metrics: pd.DataFrame,
    aggregate: pd.DataFrame,
    missingness: pd.DataFrame,
    stability: pd.DataFrame,
    stable_frequency: pd.DataFrame,
    membership: pd.DataFrame,
    split_records: list[dict[str, Any]],
    *,
    boundary: int,
    horizons: tuple[int, ...],
    gold_feature_columns: list[str],
) -> dict[str, list[str]]:
    base = run_dir.name
    files: dict[str, list[str]] = {}
    ridge = importance.loc[
        importance.model.eq("ridge") & importance.delta_rmse.notna()
    ].copy()
    # 01 Individual feature importance, fold uncertainty shown as error bars.
    fig, axes = plt.subplots(1, 3, figsize=(21, 12), sharex=False)
    for ax, horizon in zip(axes, horizons):
        part = (
            ridge.loc[ridge.horizon.eq(horizon)]
            .groupby("feature")
            .agg(
                mean=("delta_rmse", "mean"),
                sd=("delta_rmse", "std"),
            )
            .sort_values("mean", ascending=False)
            .head(30)
            .sort_values("mean")
        )
        if part.empty:
            ax.text(
                0.5,
                0.5,
                "Insufficient importance evidence",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        else:
            ax.barh(
                part.index,
                part["mean"],
                xerr=part["sd"].fillna(0),
                color="#3569A8",
                alpha=0.9,
            )
            ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"H{horizon}: top features")
        ax.set_xlabel("Permutation ΔRMSE (positive = loss worsens)")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("01 | Individual feature importance (Ridge, outer validation)", y=1.01)
    fig.tight_layout()
    files["01_individual_top30"] = _save_figure(
        fig, run_dir, f"{base}_01_individual_top30"
    )

    # 02 Grouped cluster permutation importance.
    fig, axes = plt.subplots(1, 3, figsize=(21, 10))
    for ax, horizon in zip(axes, horizons):
        part = (
            cluster_stability.loc[cluster_stability.horizon.eq(horizon)]
            .sort_values("mean_delta_rmse", ascending=False)
            .head(15)
            .sort_values("mean_delta_rmse")
            if len(cluster_stability)
            else pd.DataFrame()
        )
        if part.empty:
            ax.text(
                0.5,
                0.5,
                "No stable cluster signatures",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        else:
            labels = [
                f"{int(r.cluster_size)} features: {str(r.members)[:45]}"
                for r in part.itertuples()
            ]
            ax.barh(labels, part.mean_delta_rmse, color="#7A5195")
            ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"H{horizon}")
        ax.set_xlabel("Mean joint ΔRMSE")
        ax.tick_params(axis="y", labelsize=6)
    fig.suptitle("02 | Correlated cluster importance across outer folds", y=1.01)
    fig.tight_layout()
    files["02_grouped_cluster_importance"] = _save_figure(
        fig, run_dir, f"{base}_02_grouped_cluster_importance"
    )

    # 03 Cross-horizon importance heatmap.
    top = (
        ridge.groupby("feature")
        .delta_rmse.mean()
        .sort_values(ascending=False)
        .head(35)
        .index.tolist()
        if len(ridge)
        else []
    )
    heat = (
        ridge.loc[ridge.feature.isin(top)]
        .pivot_table(
            index="feature", columns="horizon", values="delta_rmse", aggfunc="mean"
        )
        .reindex(index=top)
        if top
        else pd.DataFrame()
    )
    files["03_importance_by_horizon"] = _save_figure(
        _plot_heatmap(
            heat,
            "03 | Individual permutation importance across horizons",
            cbar="Mean outer-fold ΔRMSE",
            figsize=(10, max(9, 0.28 * max(1, len(heat)))),
        ),
        run_dir,
        f"{base}_03_importance_by_horizon",
    )

    # 04 Importance values across all outer folds for the most informative features.
    fig, ax = plt.subplots(figsize=(14, 9))
    top15 = (
        ridge.loc[ridge.horizon.eq(1)]
        .groupby("feature")
        .delta_rmse.mean()
        .nlargest(15)
        .index.tolist()
    )
    if top15:
        plot = ridge.loc[ridge.feature.isin(top15)]
        for feature, part in plot.groupby("feature"):
            ax.plot(part.fold, part.delta_rmse, marker="o", alpha=0.7, label=feature)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("Permutation ΔRMSE")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7)
    else:
        ax.text(
            0.5,
            0.5,
            "Insufficient importance evidence",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set_title("04 | H1 feature importance stability across chronological folds")
    ax.set_xlabel("Outer validation fold")
    fig.tight_layout()
    files["04_importance_stability"] = _save_figure(
        fig, run_dir, f"{base}_04_importance_stability"
    )

    # 05 Inner-fold stable feature selection frequency.
    fig, axes = plt.subplots(1, 3, figsize=(18, 10))
    for ax, horizon in zip(axes, horizons):
        part = (
            stable_frequency.loc[stable_frequency.horizon.eq(horizon)]
            .sort_values("selection_frequency", ascending=False)
            .head(30)
            .sort_values("selection_frequency")
            if len(stable_frequency)
            else pd.DataFrame()
        )
        if len(part):
            ax.barh(part.feature, part.selection_frequency, color="#2A9D8F")
        else:
            ax.text(
                0.5,
                0.5,
                "No selected features",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        ax.set(xlim=(0, 1), title=f"H{horizon}", xlabel="Outer folds selected")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("05 | Feature selection frequency from nested inner folds", y=1.01)
    fig.tight_layout()
    files["05_selection_frequency"] = _save_figure(
        fig, run_dir, f"{base}_05_selection_frequency"
    )

    # 06 Fold-local correlation cluster membership. Cluster IDs are local to each column/fold.
    if len(membership):
        membership = membership.copy()
        membership["fold_horizon"] = (
            membership.fold + " H" + membership.horizon.astype(str)
        )
        cluster_map = membership.pivot(
            index="feature", columns="fold_horizon", values="cluster_id"
        )
        feature_order = list(gold_feature_columns) + [
            c for c in cluster_map.index if c not in gold_feature_columns
        ]
        cluster_map = cluster_map.reindex(index=feature_order)
    else:
        cluster_map = pd.DataFrame()
    files["06_correlation_cluster_membership"] = _save_figure(
        _plot_heatmap(
            cluster_map,
            "06 | Training-only cluster membership by outer fold",
            cmap="tab20",
            center=None,
            figsize=(14, 24),
            cbar="Fold-local cluster ID",
        ),
        run_dir,
        f"{base}_06_correlation_cluster_membership",
    )

    # 07 Feature-group ablations.
    fig, axes = plt.subplots(1, 3, figsize=(20, 8), sharey=True)
    for ax, horizon in zip(axes, horizons):
        part = aggregate.loc[
            aggregate.horizon.eq(horizon) & aggregate.model.isin(["ridge", "autogluon"])
        ]
        for model, subset in part.groupby("model"):
            subset = subset.loc[
                subset.feature_set.isin(
                    [
                        "gold_only",
                        "gold_silver",
                        "gold_market",
                        "gold_macro_cot",
                        "all_features",
                    ]
                )
            ]
            ax.plot(subset.feature_set, subset.mean_rmse, marker="o", label=model)
        ax.set_title(f"H{horizon}")
        ax.set_ylabel("Mean outer-fold return RMSE")
        ax.tick_params(axis="x", labelrotation=40)
        ax.legend()
    fig.suptitle(
        "07 | Feature-group ablation on identical outer validation timestamps", y=1.02
    )
    fig.tight_layout()
    files["07_feature_group_ablation"] = _save_figure(
        fig, run_dir, f"{base}_07_feature_group_ablation"
    )

    # 08 Full versus reduced subsets.
    fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)
    for ax, horizon in zip(axes, horizons):
        part = aggregate.loc[
            aggregate.horizon.eq(horizon)
            & aggregate.feature_set.isin(
                ["all_features", "stable_features", "cluster_representatives"]
            )
            & aggregate.model.isin(["ridge", "autogluon"])
        ]
        for model, subset in part.groupby("model"):
            ax.plot(subset.feature_set, subset.mean_rmse, marker="o", label=model)
        ax.set_title(f"H{horizon}")
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend()
    fig.suptitle("08 | Full 117-feature versus nested reduced sets", y=1.02)
    fig.tight_layout()
    files["08_full_vs_reduced"] = _save_figure(
        fig, run_dir, f"{base}_08_full_vs_reduced"
    )

    # 09 Missingness and performance coverage.
    fig, axes = plt.subplots(1, 3, figsize=(19, 8), sharey=False)
    for ax, horizon in zip(axes, horizons):
        part = missingness.loc[
            missingness.horizon.eq(horizon)
            & missingness.comparison_window.isin(
                [
                    "all_common_validation_timestamps",
                    "paired_complete_case_timestamps",
                    "outer_validation_frozen_by_inner_selection",
                ]
            )
        ]
        if len(part):
            means = part.groupby("policy").agg(
                rmse=("return_rmse", "mean"),
                coverage=("evaluation_retention_fraction", "mean"),
            )
            ax.bar(means.index, means.rmse, color="#E07A5F")
            ax.set_ylabel("Return RMSE")
            ax.tick_params(axis="x", labelrotation=45)
            right = ax.twinx()
            right.plot(
                np.arange(len(means)), means.coverage, color="#2A9D8F", marker="o"
            )
            right.set_ylim(0, 1.05)
            right.set_ylabel("Evaluation retention")
        ax.set_title(f"H{horizon}")
    fig.suptitle(
        "09 | Missing-data policy: paired prediction error and sample coverage", y=1.02
    )
    fig.tight_layout()
    files["09_missingness_coverage"] = _save_figure(
        fig, run_dir, f"{base}_09_missingness_coverage"
    )

    # 10 Forecast correlation by feature set.
    forecast_corr = metrics.loc[metrics.model.eq("ridge")].pivot_table(
        index="feature_set",
        columns="horizon",
        values="mean_forecast_correlation",
        aggfunc="mean",
    )
    files["10_forecast_correlation_by_subset"] = _save_figure(
        _plot_heatmap(
            forecast_corr,
            "10 | Forecast correlation with realized returns by feature set",
            cmap="vlag",
            center=0,
            figsize=(10, 7),
            cbar="Forecast correlation",
        ),
        run_dir,
        f"{base}_10_forecast_correlation_by_subset",
    )

    # 11 Directional accuracy compared with an always-positive decision rule.
    fig, axes = plt.subplots(1, 3, figsize=(20, 8), sharey=True)
    for ax, horizon in zip(axes, horizons):
        part = metrics.loc[metrics.horizon.eq(horizon) & metrics.model.eq("ridge")]
        if len(part):
            xloc = np.arange(len(part))
            ax.bar(
                xloc - 0.18,
                part.mean_directional_accuracy,
                width=0.36,
                label="Forecast",
            )
            ax.bar(
                xloc + 0.18,
                part.mean_always_positive_accuracy,
                width=0.36,
                label="Always positive",
            )
            ax.set_xticks(xloc, part.feature_set, rotation=45, ha="right")
            ax.legend()
        ax.set_ylim(0, 1)
        ax.set_title(f"H{horizon}")
        ax.set_ylabel("Directional accuracy")
    fig.suptitle("11 | Directional accuracy versus always-positive baseline", y=1.02)
    fig.tight_layout()
    files["11_directional_accuracy"] = _save_figure(
        fig, run_dir, f"{base}_11_directional_accuracy"
    )

    # 12 Original-timeline nested split map.
    fig, ax = plt.subplots(figsize=(16, max(8, 0.42 * len(split_records))))
    ylabels = []
    for row_i, record in enumerate(split_records):
        horizon, fold = record["horizon"], record["fold"]
        train = record["outer_train_indices"]
        valid = record["outer_validation_indices"]
        ylabels.append(f"H{horizon} {fold}")
        ax.barh(
            row_i,
            max(train) - min(train) + 1,
            left=min(train),
            height=0.55,
            color="#B8C4CC",
            label="Outer training" if row_i == 0 else None,
        )
        ax.barh(
            row_i,
            max(valid) - min(valid) + 1,
            left=min(valid),
            height=0.55,
            color="#3569A8",
            label="Outer validation" if row_i == 0 else None,
        )
        for inner in record["inner_folds"]:
            v = inner["validation_indices"]
            ax.barh(
                row_i,
                max(v) - min(v) + 1,
                left=min(v),
                height=0.18,
                color="#E9C46A",
                label="Inner validation"
                if row_i == 0 and inner["name"] == record["inner_folds"][0]["name"]
                else None,
            )
    ax.axvline(
        boundary, color="#C1121F", ls="--", label="Inspected-period boundary 2064"
    )
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set_xlabel("Original canonical timeline row index")
    ax.set_title("12 | Nested walk-forward partitions and strict evaluation boundary")
    ax.legend(loc="upper center", ncol=4)
    ax.invert_yaxis()
    fig.tight_layout()
    files["12_nested_evaluation_timeline"] = _save_figure(
        fig, run_dir, f"{base}_12_nested_evaluation_timeline"
    )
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
                pairs.update(
                    (names[i], names[j])
                    for i in range(len(names))
                    for j in range(i + 1, len(names))
                )
            pair_sets[fold] = pairs
        folds = sorted(pair_sets)
        for i, left in enumerate(folds):
            for right in folds[i + 1 :]:
                union = pair_sets[left] | pair_sets[right]
                intersection = pair_sets[left] & pair_sets[right]
                rows.append(
                    {
                        "horizon": int(horizon),
                        "fold_a": left,
                        "fold_b": right,
                        "co_cluster_pair_count_a": len(pair_sets[left]),
                        "co_cluster_pair_count_b": len(pair_sets[right]),
                        "shared_co_cluster_pairs": len(intersection),
                        "union_co_cluster_pairs": len(union),
                        "jaccard_co_cluster_stability": len(intersection) / len(union)
                        if union
                        else 1.0,
                    }
                )
    return pd.DataFrame(rows)


def _prediction_correlation(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (horizon, model), part in predictions.loc[
        predictions.feature_set.isin(
            [
                "gold_only",
                "gold_silver",
                "gold_market",
                "gold_macro_cot",
                "all_features",
                "cluster_representatives",
                "stable_features",
            ]
        )
    ].groupby(["horizon", "model"]):
        pivot = part.pivot(
            index="original_timeline_index",
            columns="feature_set",
            values="predicted_return",
        )
        matrix = pivot.corr()
        for a in matrix.index:
            for b in matrix.columns:
                rows.append(
                    {
                        "horizon": int(horizon),
                        "model": model,
                        "feature_set_a": a,
                        "feature_set_b": b,
                        "prediction_correlation": matrix.loc[a, b],
                        "common_timestamps": int(pivot[[a, b]].dropna().shape[0]),
                    }
                )
    return pd.DataFrame(rows)


def _missingness_distribution_shift(
    x: pd.DataFrame, train_rows: np.ndarray, feature_groups: dict[str, list[str]]
) -> pd.DataFrame:
    data = x.loc[train_rows]
    complete = data.notna().all(axis=1)
    group_for = {
        feature: group
        for group, features in feature_groups.items()
        for feature in features
    }
    records = []
    for feature in data.columns:
        observed = data[feature].dropna().to_numpy(float)
        complete_values = data.loc[complete, feature].dropna().to_numpy(float)
        pooled = (
            np.sqrt((np.var(observed, ddof=1) + np.var(complete_values, ddof=1)) / 2)
            if len(observed) > 1 and len(complete_values) > 1
            else np.nan
        )
        records.append(
            {
                "feature": feature,
                "feature_group": group_for.get(feature, "unknown"),
                "training_rows": len(data),
                "complete_case_rows": int(complete.sum()),
                "observed_feature_rows": int(len(observed)),
                "missingness_rate": float(data[feature].isna().mean()),
                "all_observed_mean": float(np.mean(observed))
                if len(observed)
                else np.nan,
                "complete_case_mean": float(np.mean(complete_values))
                if len(complete_values)
                else np.nan,
                "standardized_mean_difference": (
                    (float(np.mean(complete_values)) - float(np.mean(observed)))
                    / pooled
                    if len(complete_values)
                    and len(observed)
                    and pooled
                    and np.isfinite(pooled)
                    else np.nan
                ),
                "interpretation": "descriptive coverage shift; not imputed or causal",
            }
        )
    return pd.DataFrame(records)


def write_research_report(
    run_dir: Path,
    *,
    x: pd.DataFrame,
    boundary: int,
    final_training_rows: np.ndarray,
    dates: pd.Series,
    aggregate_metrics: pd.DataFrame,
    importance_stability: pd.DataFrame,
    inner_policy_rows: list[pd.DataFrame],
    missingness_rows: list[dict[str, Any]],
    model_configs: dict[str, Any],
    global_decision: str,
    ag_time_limit: int,
    horizons: tuple[int, ...],
    seed: int,
    permutation_repeats: int,
    block_length: int,
    bootstrap_replicates: int,
) -> tuple[int, int | None]:
    """Write the interpretation report and return manifest coverage counts."""
    complete_train_count = int(x.loc[final_training_rows].notna().all(axis=1).sum())
    first_complete_train = (
        int(
            final_training_rows[
                np.flatnonzero(
                    x.loc[final_training_rows].notna().all(axis=1).to_numpy()
                )[0]
            ]
        )
        if complete_train_count
        else None
    )
    ridge_rows = aggregate_metrics.loc[aggregate_metrics.model.eq("ridge")]
    group_report = ridge_rows.loc[
        ridge_rows.feature_set.isin(
            [
                "gold_only",
                "gold_silver",
                "gold_market",
                "gold_macro_cot",
                "all_features",
                "cluster_representatives",
                "stable_features",
            ]
        )
    ]
    top_importance = (
        importance_stability.sort_values(
            ["positive_importance_frequency", "mean_importance"],
            ascending=[False, False],
        )
        .groupby("horizon", sort=True)
        .head(5)
    )
    decisions_summary = (
        importance_stability.groupby(["horizon", "research_decision"])
        .size()
        .unstack(fill_value=0)
        if len(importance_stability)
        else pd.DataFrame()
    )
    mean_rmse_table = group_report.pivot_table(
        index="feature_set", columns="horizon", values="mean_rmse"
    )
    metric_lines = [
        "| Feature set | H1 RMSE | H5 RMSE | H20 RMSE |",
        "|---|---:|---:|---:|",
    ]
    for feature_set, row in mean_rmse_table.iterrows():
        vals = [
            f"{row.get(h, np.nan):.6f}" if pd.notna(row.get(h, np.nan)) else "n/a"
            for h in horizons
        ]
        metric_lines.append(f"| `{feature_set}` | " + " | ".join(vals) + " |")
    metric_table = "\n".join(metric_lines)
    top_lines = []
    for h in horizons:
        part = top_importance.loc[top_importance.horizon.eq(h)]
        top_lines.append(
            f"### H{h}\n"
            + (
                "\n".join(
                    f"- `{r.feature}`: mean ΔRMSE={r.mean_importance:.6g}, positive in {r.positive_importance_frequency:.0%} of folds, decision `{r.research_decision}`."
                    for r in part.itertuples()
                )
                or "- No importance estimates were available."
            )
        )
    top_text = "\n\n".join(top_lines)
    decisions_text = (
        decisions_summary.to_markdown()
        if len(decisions_summary)
        else "No feature decisions were available."
    )
    cluster_stability = pd.read_csv(run_dir / "cluster_stability_across_folds.csv")
    mean_cluster_jaccard = (
        cluster_stability.groupby("horizon")
        .jaccard_co_cluster_stability.mean()
        .to_dict()
        if len(cluster_stability)
        else {}
    )
    inner_policy = (
        pd.concat(inner_policy_rows, ignore_index=True)
        if inner_policy_rows
        else pd.DataFrame()
    )
    chosen_policy_counts = (
        inner_policy.groupby("policy").size().to_dict() if len(inner_policy) else {}
    )
    missing_summary = pd.DataFrame(missingness_rows)
    policy_performance = (
        missing_summary.loc[
            missing_summary.comparison_window.eq("paired_complete_case_timestamps")
        ]
        .groupby(["horizon", "policy"])
        .return_rmse.mean()
        .unstack()
        if len(missing_summary)
        else pd.DataFrame()
    )
    missing_lines = [
        "| Horizon | " + " | ".join(f"{c}" for c in policy_performance.columns) + " |",
        "|---|" + "|".join("---:" for _ in policy_performance.columns) + "|",
    ]
    for horizon, row in policy_performance.iterrows():
        missing_lines.append(
            f"| H{horizon} | "
            + " | ".join(
                f"{row[c]:.6f}" if pd.notna(row[c]) else "n/a"
                for c in policy_performance.columns
            )
            + " |"
        )
    missing_table = (
        "\n".join(missing_lines)
        if len(policy_performance)
        else "No paired policy metrics were available."
    )
    failed_ag = sum(
        1
        for key, value in model_configs.items()
        if key.startswith("autogluon:") and value.get("status") == "FAILED"
    )
    fitted_ag = sum(
        1
        for key, value in model_configs.items()
        if key.startswith("autogluon:") and value.get("status") == "FIT"
    )
    report = f"""# Leakage-safe Gold feature importance research

## Research design and leakage audit

This run uses the canonical dataset timeline and the frozen development boundary at original row **{boundary}**. Every target is constructed as `log(close[t+h] / close[t])`, and every training or validation example must satisfy `t + h < {boundary}`. The 3 outer validation folds are chronological; each fold's model selection, missingness-policy comparison, representative choice, and stable-subset construction use only nested inner folds. Outer validation predictions are generated only after those choices are frozen. Validation timestamps are common across all feature-set ablations within each horizon/fold. No evaluation-period outcome was read for this analysis.

Horizon-aware purging requires `training_origin + h < later_validation_start`. The frozen H1 fold boundaries are reconstructed on the original row IDs for H1/H5/H20; row 2,063 is excluded whenever its target would reach row 2,064. Features are lagged/past-looking by dataset contract, so no extra look-ahead feature window purge is applied. Source publication and bar-completion times remain unverified, so temporal labels do not establish point-in-time availability.

Correlations and clusters are re-estimated inside each fold's training rows using pairwise Pearson estimates with at least 30 paired observations. Average linkage uses distance `1 - abs(r)` and a 0.10 cut. Unsupported/undefined pair edges are assigned maximum distance so they cannot create a high-correlation cluster; constants/unsupported features remain singletons. Cluster membership is descriptive: no feature is removed solely due to correlation. The prior phase-one matrix was checked for feature identity and fingerprinted as reference only; it did not supply fold membership or selection decisions.

The stable feature selector computes synchronized contiguous-block permutation ΔRMSE inside two expanding inner folds, ranks features by positive-importance frequency and mean ΔRMSE, and evaluates candidate subset sizes {5, 10, 20, 30} with a one-standard-error rule. Features with positive importance in both inner folds form the preferred ordering; an explicitly flagged inner-rank fallback is used if none qualify. AutoGluon receives an additional chronological tuning tail wholly inside outer training. Ridge alpha is fixed at 10 before evaluation. Ridge medians/scalers are fitted only on its training rows; AutoGluon uses its native missing-value support. Permutation shuffles move contiguous blocks together; cluster perturbations synchronize all member columns.

## Coverage and missingness

The saved dataset has 2,580 observations and the existing complete-case model artifact reports 1,406 eligible rows. In this development-only analysis, {len(final_training_rows):,} pre-boundary training rows contain {complete_train_count:,} all-feature complete cases ({complete_train_count / len(final_training_rows):.1%}); the earliest complete development row is {dates.iloc[first_complete_train].strftime("%Y-%m-%d") if first_complete_train is not None else "unavailable"}. No holdout rows contribute to that development count. `feature_missingness_by_fold.csv` and `missingness_group_coverage.csv` report fold-specific availability. `missingness_distribution_shift.csv` compares observed feature values in the complete-case subset with the development training sample and labels the difference as descriptive.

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
- Random seed: {seed}; individual/group permutations: {permutation_repeats} synchronized block repeats; block length: {block_length}; dependence-aware bootstrap replicates: {bootstrap_replicates}.
- AutoGluon time limit per configuration: {ag_time_limit} seconds; model preset: `medium_quality_faster_train`; Ridge alpha: 10.
- All 12 required figures are exported as PNG (300 DPI), SVG, and PDF. Figure data are drawn from the CSV artifacts in this run.
"""
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    return complete_train_count, first_complete_train
