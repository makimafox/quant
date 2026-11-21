"""Reproducible correlation and redundancy analysis for the frozen Gold features."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

from quant.eda.datasets import load_dataset
from quant.features.gold import (
    GOLD_COT_FEATURES, GOLD_CROSS_ASSET_FEATURES, GOLD_FEATURE_COLUMNS,
    GOLD_INTERACTION_FEATURES, GOLD_MACRO_FEATURES, GOLD_PRICE_FEATURES,
    GOLD_RISK_FEATURES,
)


DATASET_DEFAULT = Path("data/processed/gold-model-dataset-all-features")
COMPLETE_CASE_DEFAULT = Path("reports/models/gold/research_complete_case_final2_20261118/complete_case_features.csv")
OUTPUT_DEFAULT = Path("reports/figures/gold_feature_correlation")
HIGH_CORRELATION_THRESHOLD = 0.90
MIN_PAIR_OBSERVATIONS = 30
NEAR_CONSTANT_DOMINANCE = 0.99


def _feature_groups(columns: list[str]) -> dict[str, list[str]]:
    """Map features from their builder definitions and explicit semantic tuples."""
    silver_builder = [name for name in columns if name.startswith("silver_")]
    market_builder = [name for name in columns if name.startswith("market_")]
    gold_price = list(GOLD_PRICE_FEATURES + GOLD_RISK_FEATURES)
    gold_silver = [name for name in GOLD_CROSS_ASSET_FEATURES if "silver" in name]
    gold_market = [name for name in GOLD_CROSS_ASSET_FEATURES if name not in gold_silver and name not in {
        "gold_gold_minus_sp500_momentum20_lagged",
    }]
    interactions = list(GOLD_INTERACTION_FEATURES) + ["gold_gold_minus_sp500_momentum20_lagged"]
    groups = {
        "Gold": [*gold_price],
        "Silver": [*silver_builder, *gold_silver],
        "Market": [*market_builder, *gold_market],
        "Macro/COT": list(GOLD_MACRO_FEATURES + GOLD_COT_FEATURES),
        "Interactions": interactions,
    }
    groups = {name: [col for col in cols if col in columns] for name, cols in groups.items()}
    declared = [col for cols in groups.values() for col in cols]
    missing = sorted(set(columns) - set(declared))
    repeated = sorted({col for col in declared if declared.count(col) > 1})
    if missing or repeated:
        raise ValueError(f"feature provenance mapping incomplete; missing={missing}, repeated={repeated}")
    return groups


def _correlations(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    values = frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    corr = values.corr(method="pearson", min_periods=2)
    counts = values.notna().astype(np.int32).T @ values.notna().astype(np.int32)
    counts = pd.DataFrame(counts, index=values.columns, columns=values.columns)
    stats = pd.DataFrame({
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
    })
    stats["constant"] = (stats["unique_values"] <= 1) | stats["standard_deviation"].fillna(0).eq(0)
    stats["near_constant"] = (~stats["constant"]) & stats["most_common_share"].ge(NEAR_CONSTANT_DOMINANCE)
    stats["insufficient_sample_coverage"] = stats["valid_observations"].lt(MIN_PAIR_OBSERVATIONS)
    return corr, counts, stats


def _cluster(corr: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average linkage on 1-|r|; undefined pairs get maximum distance 1."""
    matrix = corr.to_numpy(dtype=float)
    distance = np.where(np.isfinite(matrix), 1 - np.abs(matrix), 1.0)
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0.0)
    if not np.isfinite(distance).all() or not np.allclose(distance, distance.T) or not np.allclose(np.diag(distance), 0):
        raise ValueError("correlation-derived distance matrix failed symmetry/finite/diagonal validation")
    tree = linkage(squareform(distance, checks=True), method="average", optimal_ordering=True)
    return distance, tree, leaves_list(tree)


def _pair_table(corr: pd.DataFrame, counts: pd.DataFrame, groups: dict[str, list[str]],
                threshold: float | None = HIGH_CORRELATION_THRESHOLD) -> pd.DataFrame:
    group_for = {feature: group for group, features in groups.items() for feature in features}
    records: list[dict[str, Any]] = []
    columns = list(corr.columns)
    for i, left in enumerate(columns):
        for right in columns[i + 1:]:
            value = corr.loc[left, right]
            if pd.notna(value) and (threshold is None or abs(value) >= threshold):
                records.append({
                    "feature_a": left, "feature_b": right, "pearson_correlation": float(value),
                    "absolute_correlation": abs(float(value)),
                    "valid_paired_observations": int(counts.loc[left, right]),
                    "feature_group_a": group_for[left], "feature_group_b": group_for[right],
                })
    return pd.DataFrame(records, columns=["feature_a", "feature_b", "pearson_correlation", "absolute_correlation",
                                         "valid_paired_observations", "feature_group_a", "feature_group_b"]
                        ).sort_values(["absolute_correlation", "feature_a", "feature_b"], ascending=[False, True, True]).reset_index(drop=True)


def _group_summary(corr: pd.DataFrame, groups: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_figure(fig: plt.Figure, output: Path, stem: str) -> list[str]:
    paths = []
    for extension in ("png", "svg", "pdf"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=300 if extension == "png" else None, bbox_inches="tight")
        paths.append(path.name)
    plt.close(fig)
    return paths


def _heatmap(matrix: pd.DataFrame, title: str, *, signed: bool = True, figsize: tuple[float, float] | None = None,
             xlabels: bool = True, ylabels: bool = True, colorbar_label: str | None = None) -> plt.Figure:
    nrow, ncol = matrix.shape
    if figsize is None:
        figsize = (max(12, min(34, 0.31 * ncol + 5)), max(10, min(34, 0.29 * nrow + 4)))
    fig, ax = plt.subplots(figsize=figsize)
    cmap, vmin, vmax = ("vlag", -1, 1) if signed else ("mako", 0, 1 if title.startswith("04") else max(1, float(np.nanmax(matrix.to_numpy()))))
    import seaborn as sns
    sns.heatmap(matrix, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, center=0 if signed else None,
                mask=matrix.isna(), square=nrow == ncol, cbar_kws={"label": colorbar_label or ("Pearson correlation (r)" if signed else "Valid paired observations (count)")},
                xticklabels=xlabels, yticklabels=ylabels)
    ax.set_title(title, pad=18)
    ax.tick_params(axis="x", labelrotation=90, labelsize=6 if ncol > 50 else 8)
    ax.tick_params(axis="y", labelrotation=0, labelsize=6 if nrow > 50 else 8)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    return fig


def _plot_missingness(stats: pd.DataFrame, output: Path, stem: str) -> list[str]:
    data = stats.sort_values("missingness_rate", ascending=True)
    height = max(11, 0.22 * len(data))
    fig, ax = plt.subplots(figsize=(13, height))
    colors = ["#3B6FB6" if not row.constant else "#A23B3B" for row in data.itertuples()]
    ax.barh(data.feature, data.missingness_rate * 100, color=colors)
    ax.set(xlabel="Missing observations (%)", ylabel="Feature", title="Feature missingness on chronological training rows")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _save_figure(fig, output, stem)


def run_analysis(dataset_dir: Path = DATASET_DEFAULT, complete_case_path: Path = COMPLETE_CASE_DEFAULT,
                 output_root: Path = OUTPUT_DEFAULT) -> Path:
    x, _, metadata, contract = load_dataset(dataset_dir, mode="exploratory_unverified")
    if list(x.columns) != list(contract["feature_columns"]) or len(x.columns) != 117:
        raise ValueError("frozen dataset feature order or count differs from the declared 117-feature contract")
    split_path = dataset_dir / contract["development_split"]["path"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_rows = np.asarray(split["final_development_split"]["train_row_indices"], dtype=int)
    evaluation_rows = np.asarray(split["final_development_split"]["evaluation_row_indices"], dtype=int)
    if np.intersect1d(train_rows, evaluation_rows).size or (len(train_rows) and train_rows.max() >= evaluation_rows.min()):
        raise ValueError("frozen chronological split leaks evaluation rows into training")
    if train_rows.min() < 0 or train_rows.max() >= len(x) or len(metadata) != len(x):
        raise ValueError("frozen split contains invalid row indices")
    train = x.iloc[train_rows].reset_index(drop=True)
    train_dates = metadata.iloc[train_rows]["observation_date"].astype(str)
    groups = _feature_groups(list(train.columns))
    corr, counts, stats = _correlations(train)

    saved_complete = pd.read_csv(complete_case_path)
    if "source_row_index" not in saved_complete:
        raise ValueError("saved complete-case model artifact lacks source_row_index")
    saved_rows = pd.to_numeric(saved_complete["source_row_index"], errors="raise").astype(int)
    if saved_rows.duplicated().any():
        raise ValueError("saved complete-case artifact contains duplicate source row indices")
    saved_train_rows = saved_rows[saved_rows.isin(train_rows)].to_numpy()
    complete = (saved_complete.set_index("source_row_index").loc[saved_train_rows, train.columns]
                .apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan))
    if complete.isna().any().any():
        raise ValueError("saved complete-case training rows unexpectedly contain missing features")
    if not set(saved_train_rows).issubset(set(train_rows)):
        raise ValueError("complete-case comparison contains rows outside the frozen training split")
    complete_corr, complete_counts, _ = _correlations(complete)
    delta = corr - complete_corr
    pairwise_dist, tree, order = _cluster(corr)
    ordered = list(train.columns[order])
    clustered_corr = corr.loc[ordered, ordered]
    clustered_counts = counts.loc[ordered, ordered]
    labels = fcluster(tree, t=1 - HIGH_CORRELATION_THRESHOLD, criterion="distance")
    memberships = pd.DataFrame({"feature": train.columns, "cluster_id": labels,
                                "feature_group": [{f: g for g, fs in groups.items() for f in fs}[f] for f in train.columns]})
    pairwise_pairs = _pair_table(corr, counts, groups)
    all_pairs = _pair_table(corr, counts, groups, threshold=None)
    cc_pairs = _pair_table(complete_corr, complete_counts, groups)
    group_matrix, group_pair_counts = _group_summary(corr, groups)
    cluster_summary = (memberships.groupby("cluster_id").agg(
        feature_count=("feature", "size"), features=("feature", lambda x: "; ".join(x)),
        feature_groups=("feature_group", lambda x: "; ".join(sorted(set(x)))),
    ).reset_index())
    cluster_summary = cluster_summary.loc[cluster_summary.feature_count.gt(1)].copy()
    cluster_for = memberships.set_index("feature")["cluster_id"].to_dict()
    pairs_with_clusters = pairwise_pairs.assign(
        cluster_a=pairwise_pairs.feature_a.map(cluster_for),
        cluster_b=pairwise_pairs.feature_b.map(cluster_for),
    )
    pair_counts_by_cluster = pairs_with_clusters.loc[
        pairs_with_clusters.cluster_a.eq(pairs_with_clusters.cluster_b)
    ].groupby("cluster_a").size()
    cluster_summary["high_correlation_pair_count"] = cluster_summary.cluster_id.map(pair_counts_by_cluster).fillna(0).astype(int)

    rows = []
    for i, a in enumerate(train.columns):
        for b in list(train.columns)[i + 1:]:
            pr, cc = corr.loc[a, b], complete_corr.loc[a, b]
            rows.append({"feature_a": a, "feature_b": b,
                         "pairwise_pearson": pr, "complete_case_pearson": cc,
                         "correlation_difference_pairwise_minus_complete_case": pr - cc if pd.notna(pr) and pd.notna(cc) else np.nan,
                         "absolute_difference": abs(pr - cc) if pd.notna(pr) and pd.notna(cc) else np.nan,
                         "pairwise_valid_observations": int(counts.loc[a, b]),
                         "complete_case_valid_observations": int(complete_counts.loc[a, b]),
                         "missingness_sensitive": bool(pd.notna(pr) and pd.notna(cc) and abs(pr - cc) >= 0.10)})
    comparison = pd.DataFrame(rows).sort_values(["absolute_difference", "feature_a", "feature_b"], ascending=[False, True, True], na_position="last")
    pairs_delta = pd.DataFrame(delta.to_numpy(), index=delta.index, columns=delta.columns)

    output_root.mkdir(parents=True, exist_ok=True)
    base_name = f"{date.today().isoformat()}_phase_feature_correlation"
    run_dir = output_root / base_name
    index = 2
    while run_dir.exists():
        run_dir = output_root / f"{base_name}_{index:02d}"
        index += 1
    run_dir.mkdir()
    corr.to_csv(run_dir / "correlation_matrix.csv", na_rep="")
    counts.to_csv(run_dir / "pairwise_sample_counts.csv")
    pairwise_pairs.to_csv(run_dir / "high_correlation_pairs.csv", index=False)
    memberships.to_csv(run_dir / "feature_clusters.csv", index=False)
    pd.DataFrame({"position": np.arange(len(ordered)), "feature": ordered}).to_csv(run_dir / "clustered_feature_order.csv", index=False)
    stats.to_csv(run_dir / "missingness_summary.csv", index=False)
    comparison.to_csv(run_dir / "correlation_policy_comparison.csv", index=False)
    clustered_corr.to_csv(run_dir / "clustered_correlation_matrix.csv", na_rep="")
    clustered_counts.to_csv(run_dir / "clustered_pairwise_sample_counts.csv")
    cluster_summary.to_csv(run_dir / "cluster_summary.csv", index=False)
    cluster_summary.to_csv(run_dir / "high_correlation_cluster_summary.csv", index=False)
    group_matrix.to_csv(run_dir / "feature_group_correlation_summary.csv", na_rep="")
    group_pair_counts.to_csv(run_dir / "feature_group_pair_counts.csv")
    cc_pairs.to_csv(run_dir / "complete_case_high_correlation_pairs.csv", index=False)

    figure_stems: dict[str, list[str]] = {}
    figure_stems["01_full_matrix"] = _save_figure(_heatmap(corr, "01 | Pearson correlation — original feature order"), run_dir, f"{base_name}_01_full_matrix")
    figure_stems["02_clustered_matrix"] = _save_figure(_heatmap(clustered_corr, "02 | Hierarchically clustered Pearson correlation"), run_dir, f"{base_name}_02_clustered_matrix")
    focus = sorted(set(pairwise_pairs.feature_a) | set(pairwise_pairs.feature_b), key=ordered.index)
    if focus:
        focus_corr = corr.loc[focus, focus]
        figure_stems["03_high_correlation_subset"] = _save_figure(_heatmap(focus_corr, f"03 | Features in |r| ≥ {HIGH_CORRELATION_THRESHOLD:.2f} pairs"), run_dir, f"{base_name}_03_high_correlation_subset")
    else:
        fig, ax = plt.subplots(figsize=(8, 4)); ax.text(.5, .5, "No pairs meet |r| ≥ 0.90", ha="center", va="center"); ax.axis("off")
        figure_stems["03_high_correlation_subset"] = _save_figure(fig, run_dir, f"{base_name}_03_high_correlation_subset")
    figure_stems["04_feature_group_matrix"] = _save_figure(_heatmap(group_matrix, "04 | Mean absolute Pearson correlation by provenance group", signed=False, figsize=(10, 8), colorbar_label="Mean absolute Pearson correlation (|r|)"), run_dir, f"{base_name}_04_feature_group_matrix")
    figure_stems["05_pairwise_counts"] = _save_figure(_heatmap(counts.loc[ordered, ordered], "05 | Valid paired observations", signed=False), run_dir, f"{base_name}_05_pairwise_observation_counts")
    figure_stems["06_missingness"] = _plot_missingness(stats, run_dir, f"{base_name}_06_feature_missingness")
    figure_stems["07_policy_difference"] = _save_figure(_heatmap(pairs_delta, "07 | Pairwise minus complete-case Pearson correlation", signed=True), run_dir, f"{base_name}_07_policy_difference")

    tree_json = {"linkage_method": "average", "distance": "1 - abs(Pearson r)",
                 "undefined_correlation_policy": "assign maximum dissimilarity 1; retain undefined correlation as blank in exported matrices",
                 "cut_distance": 1 - HIGH_CORRELATION_THRESHOLD, "cluster_criterion": "distance",
                 "distance_matrix_validated": True, "linkage_matrix": tree.tolist(),
                 "features_in_order": ordered}
    (run_dir / "cluster_linkage_metadata.json").write_text(json.dumps(tree_json, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    missing = stats.set_index("feature")
    top_pairs = pairwise_pairs.head(8)
    strongest_positive = all_pairs.sort_values("pearson_correlation", ascending=False).head(5)
    strongest_negative = all_pairs.sort_values("pearson_correlation", ascending=True).head(5)
    gold_builder_features = [feature for feature in GOLD_FEATURE_COLUMNS if feature in train.columns]
    overall_redundant = len(pairwise_pairs)
    gold_pairs = sum(1 for i, a in enumerate(gold_builder_features) for b in gold_builder_features[i+1:] if pd.notna(corr.loc[a,b]) and abs(corr.loc[a,b]) >= HIGH_CORRELATION_THRESHOLD)
    total_possible = len(train.columns) * (len(train.columns) - 1) // 2
    gold_possible = len(gold_builder_features) * (len(gold_builder_features) - 1) // 2
    pairwise_only = len(set(zip(pairwise_pairs.feature_a, pairwise_pairs.feature_b)) - set(zip(cc_pairs.feature_a, cc_pairs.feature_b)))
    complete_only = len(set(zip(cc_pairs.feature_a, cc_pairs.feature_b)) - set(zip(pairwise_pairs.feature_a, pairwise_pairs.feature_b)))
    sensitive = comparison.loc[comparison.missingness_sensitive]
    insufficient = stats.loc[stats.insufficient_sample_coverage]
    dates_parsed = pd.to_datetime(train_dates)
    date_range = [dates_parsed.min().strftime("%Y-%m-%d"), dates_parsed.max().strftime("%Y-%m-%d")]
    def format_pairs(frame: pd.DataFrame) -> str:
        lines = []
        for row in frame.itertuples():
            correlation = getattr(row, "pearson_correlation", getattr(row, "pairwise_pearson", np.nan))
            observations = getattr(row, "valid_paired_observations", getattr(row, "pairwise_valid_observations", 0))
            if hasattr(row, "complete_case_pearson"):
                lines.append(
                    f"- `{row.feature_a}` / `{row.feature_b}`: r_pair={correlation:.3f}, "
                    f"r_complete={row.complete_case_pearson:.3f}, "
                    f"Δr={row.correlation_difference_pairwise_minus_complete_case:+.3f}, "
                    f"n_pair={observations}, n_complete={row.complete_case_valid_observations}."
                )
            else:
                lines.append(f"- `{row.feature_a}` / `{row.feature_b}`: r={correlation:.3f}, n={observations}.")
        return "\n".join(lines) or "- None at the specified threshold."
    cluster_lines = "\n".join(
        f"- Cluster {int(row.cluster_id)} ({int(row.feature_count)} features; {row.high_correlation_pair_count} within-cluster threshold pairs): {row.features}."
        for row in cluster_summary.itertuples()
    ) or "- No multi-feature clusters at the stated cut."
    report = f"""# Gold feature correlation and redundancy analysis

## Scope and method

This exploratory analysis covers all {len(train.columns)} frozen candidate features using {len(train):,} chronological development training rows ({date_range[0]} to {date_range[1]}). The saved evaluation/holdout rows were excluded. Pearson correlations use pairwise-complete values; each estimate's paired count is in `pairwise_sample_counts.csv`. Undefined correlations remain blank. Constant features and features with at least {NEAR_CONSTANT_DOMINANCE:.0%} modal-value share are explicitly flagged in `missingness_summary.csv`.

The alternate policy uses the saved complete-case model artifact, matched by `source_row_index`, restricted to the same training rows ({len(complete):,} observations). This preserves the model run's complete-case eligibility while preventing holdout inspection. No imputation is performed. The complete-case subset is necessarily earlier/less complete-data-rich than the full training history; differences therefore reflect both sample coverage and missingness policy.

Clustering uses average linkage on `1 - abs(r)`. Average linkage works with a general dissimilarity matrix; Ward linkage is not used because correlation-derived dissimilarities are not guaranteed Euclidean. Undefined correlations receive maximum distance 1 and remain undefined in correlation outputs. Clusters are cut at distance 0.10, corresponding to the declared |r| threshold; clusters summarize structure and do not imply interchangeability.

Feature provenance is mapped using the Gold feature builder's explicit price, risk, cross-asset, macro, COT, and interaction definitions plus the Silver and Market builder outputs. Cross-asset Gold features are grouped by the source series they depend on. Group summary values are mean absolute correlation; within-group self-pairs are excluded and contributing pair counts are in `feature_group_pair_counts.csv`.

## Findings

- {overall_redundant} unique pairs meet |r| ≥ {HIGH_CORRELATION_THRESHOLD:.2f} under pairwise-complete estimates; {pairwise_only} are unique to this policy and {complete_only} unique to complete-case.
- The full Gold builder feature universe ({len(gold_builder_features)} features, including cross-asset, macro/COT, and interaction outputs) contributes {gold_pairs}/{gold_possible} possible pairs at the threshold ({gold_pairs / max(1, gold_possible):.1%}), compared with {overall_redundant}/{total_possible} ({overall_redundant / max(1, total_possible):.1%}) across all features. By pair proportion, Gold-builder features show {('less' if gold_pairs / max(1, gold_possible) < overall_redundant / max(1, total_possible) else 'similar or greater')} redundancy.
- {len(cluster_summary)} multi-feature clusters appear at the stated linkage cut. Review `cluster_summary.csv` and `feature_clusters.csv` for memberships.
- {len(sensitive)} feature pairs shift by at least 0.10 correlation units across policies. The largest absolute differences are listed first in `correlation_policy_comparison.csv`.
- {len(insufficient)} features have fewer than {MIN_PAIR_OBSERVATIONS} nonmissing training observations and are flagged as insufficiently covered.
- Silver features have mean |r|={group_matrix.loc['Silver', 'Gold']:.3f} (n={group_pair_counts.loc['Silver', 'Gold']} feature pairs) and Market features mean |r|={group_matrix.loc['Market', 'Gold']:.3f} (n={group_pair_counts.loc['Market', 'Gold']}) against the Gold price/risk group. These are descriptive magnitudes, not direction or predictive value.

### Multi-feature cluster memberships

{cluster_lines}

### Strongest positive correlations

{format_pairs(strongest_positive)}

### Strongest negative correlations

{format_pairs(strongest_negative)}

### Highest-absolute pairs

{format_pairs(top_pairs)}

### Largest missingness-sensitive differences

{format_pairs(sensitive.head(8))}

## Follow-up

Clusters with repeated transformations, overlapping lookback windows, or close variants warrant permutation-importance stability checks and predeclared ablation experiments on training/tuning data. No feature is removed here. Correlation does not establish causation, point-in-time availability, or predictive importance. The dataset contract remains exploratory and source clocks are unverified; these results are not trading evidence. Correlations may also be unstable under regime changes and small pairwise sample sizes. Pairs with fewer than {MIN_PAIR_OBSERVATIONS} observations should be treated as insufficiently covered.

## Artifacts

Figures 01–07 are exported as PNG (300 DPI), SVG, and PDF. Empty correlation cells denote undefined estimates. Missingness and paired-count figures use explicit count/percentage units. All input and output fingerprints are recorded in `manifest.json`.
"""
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    code_path = Path(__file__).resolve()
    try:
        git_version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=code_path.parents[3], text=True).strip()
    except (subprocess.CalledProcessError, OSError):
        git_version = "unavailable"
    inputs = [dataset_dir / "X.csv", dataset_dir / "metadata.csv", dataset_dir / "contract.json", split_path, complete_case_path, code_path]
    output_files = sorted(p for p in run_dir.iterdir() if p.is_file() and p.name != "manifest.json")
    manifest = {
        "analysis": "gold_feature_correlation", "dataset_path": str(dataset_dir),
        "dataset_fingerprint_sha256": _sha256(dataset_dir / "X.csv"),
        "input_sha256": {str(p): _sha256(p) for p in inputs},
        "output_sha256": {p.name: _sha256(p) for p in output_files},
        "sample_window": {"start": date_range[0], "end": date_range[1], "training_rows": len(train),
                          "complete_case_training_rows": len(complete), "excluded_evaluation_rows": len(evaluation_rows)},
        "correlation_policy": {"primary": "Pearson pairwise-complete on frozen chronological training rows",
                               "comparison": "saved model complete-case rows matched by source_row_index and restricted to training split",
                               "minimum_pairs_for_estimate": 2, "undefined": "blank; never replaced by zero"},
        "code_version": {"git_commit": git_version, "module_sha256": _sha256(code_path)},
        "feature_count": len(train.columns), "feature_order": list(train.columns),
        "feature_groups": groups, "high_correlation_threshold": HIGH_CORRELATION_THRESHOLD,
        "cluster_metadata": tree_json, "figure_files": figure_stems,
        "reproducibility": {"library_versions": {"numpy": np.__version__, "pandas": pd.__version__,
                                                    "matplotlib": matplotlib.__version__},
                            "dataset_contract_version": contract.get("contract_version")},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_DEFAULT)
    parser.add_argument("--complete-case", type=Path, default=COMPLETE_CASE_DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    print(run_analysis(args.dataset, args.complete_case, args.output))


if __name__ == "__main__":
    main()
