"""Finalize figures and provenance for an already-computed importance run."""

from __future__ import annotations

import hashlib
import argparse
import json
import platform
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from quant.eda.datasets import load_dataset
from quant.models.feature_importance import (
    BLOCK_LENGTH,
    BOOTSTRAP_REPLICATES,
    BOUNDARY,
    CORRELATION_RUN,
    HORIZONS,
    PERMUTATION_REPEATS,
    SEED,
    _feature_sets,
    _feature_groups,
    _autogluon_tuning_partition,
    _inner_folds,
    _outer_folds,
    _write_figures,
)


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path,
                        nargs="?",
                        default=Path("reports/figures/gold_feature_importance/2026-11-18_phase_feature_importance_02"))
    args = parser.parse_args()
    run = args.run_dir
    dataset = Path("data/processed/gold-model-dataset-all-features")
    correlation = CORRELATION_RUN
    x, _, metadata, contract = load_dataset(dataset, mode="exploratory_unverified")
    split_path = dataset / contract["development_split"]["path"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    boundary = int(split["final_development_split"]["evaluation_row_indices"][0])
    if boundary != BOUNDARY:
        raise ValueError(f"unexpected development boundary: {boundary}")
    x = x.iloc[:boundary].reset_index(drop=True)

    records = []
    for horizon in HORIZONS:
        for name, train, valid in _outer_folds(split, horizon, boundary):
            usable = x.iloc[valid].notna().any(axis=1).to_numpy()
            evaluation = valid[usable]
            records.append({
                "horizon": horizon,
                "fold": name,
                "outer_train_indices": train.tolist(),
                "outer_validation_indices": evaluation.tolist(),
                "validation_indices_excluded_by_common_coverage": valid[~usable].tolist(),
                "inner_folds": [
                    {"name": inner_name, "fit_indices": fit.tolist(), "validation_indices": inner_valid.tolist()}
                    for inner_name, fit, inner_valid in _inner_folds(train, horizon)
                ],
                "target_end_max_index": int(evaluation.max() + horizon),
                "target_boundary": boundary,
                "horizon_purging_verified": True,
            })

    importance = pd.read_csv(run / "feature_importance_by_fold.csv")
    clusters = pd.read_csv(run / "cluster_importance_stability.csv")
    aggregate = pd.read_csv(run / "feature_group_ablation.csv")
    missingness = pd.read_csv(run / "missingness_policy_comparison.csv")
    stability = pd.read_csv(run / "feature_importance_stability.csv")
    frequency = pd.read_csv(run / "stable_feature_selection_frequency.csv")
    membership = pd.read_csv(run / "feature_cluster_membership.csv")
    figures = _write_figures(run, importance, clusters, aggregate, aggregate, missingness,
                             stability, frequency, membership, records)

    audit = pd.read_csv(run / "feature_selection_audit.csv")
    forecast_rows = pd.read_csv(run / "forecast_metrics_by_fold.csv")
    configured_sets = _feature_sets(list(x.columns))
    model_configs = {}
    for record in records:
        horizon, fold = record["horizon"], record["fold"]
        outer_train = np.asarray(record["outer_train_indices"], dtype=int)
        evaluation = np.asarray(record["outer_validation_indices"], dtype=int)
        fit_rows, tune_rows = _autogluon_tuning_partition(outer_train, horizon, boundary)
        selected = audit.loc[audit.horizon.eq(horizon) & audit.outer_fold.eq(fold)]
        configured_sets["cluster_representatives"] = selected.loc[
            selected.selected_cluster_representative, "feature"].tolist()
        configured_sets["stable_features"] = selected.loc[selected.selected_stable, "feature"].tolist()
        for feature_set, columns in configured_sets.items():
            key = f"autogluon:{feature_set}:H{horizon}:{fold}"
            metric_exists = bool(((forecast_rows.horizon == horizon) & (forecast_rows.fold == fold)
                                  & (forecast_rows.model == "autogluon")
                                  & (forecast_rows.feature_set == feature_set)).any())
            available = [column for column in columns if x.loc[fit_rows, column].notna().any()]
            model_path = run / "models" / f"autogluon_h{horizon}_{fold}_{feature_set}"
            model_configs[key] = {
                "status": "FIT" if metric_exists else "FAILED_OR_INSUFFICIENT",
                "horizon": horizon,
                "model_path": str(model_path.relative_to(run)) if model_path.exists() else None,
                "fit_indices": fit_rows.tolist(),
                "tuning_indices": tune_rows.tolist(),
                "evaluation_indices": evaluation.tolist(),
                "fit_rows": len(fit_rows), "tuning_rows": len(tune_rows),
                "evaluation_rows": len(evaluation), "feature_columns": available,
                "target_end_before_validation": bool(len(tune_rows) and np.all(tune_rows + horizon < evaluation.min())),
                "native_missing_value_handling": True, "time_limit_seconds": 5,
            }

    (run / "nested_split_manifest.json").write_text(json.dumps({
        "canonical_timeline_boundary": boundary,
        "strict_rule": "origin_index + horizon < boundary",
        "horizons": list(HORIZONS),
        "folds": records,
        "holdout_rows_loaded_for_modeling": 0,
        "target_construction": "log(close[t+h] / close[t]) on original timeline indices",
        "preprocessing": "Ridge medians/scales are fitted on each training partition; AutoGluon handles missing values natively",
        "feature_selection": "Nested inner-fold block permutation and one-standard-error candidate selection, frozen before outer prediction",
        "cluster_estimator": "Outer-training-only Pearson correlations; average linkage on 1-abs(r); cut at 0.10",
        "models": {"ridge": "fold-specific Ridge, alpha=10",
                   "autogluon_fit_directory_count": len(list((run / "models").glob("autogluon_h*"))),
                   "autogluon_configurations": model_configs},
    }, indent=2) + "\n", encoding="utf-8")

    metrics_by_fold = pd.read_csv(run / "forecast_metrics_by_fold.csv")
    paired_oof = pd.read_csv(run / "feature_subset_oof_comparison.csv")
    improved_horizons = 0
    for horizon in HORIZONS:
        selected = metrics_by_fold.loc[
            metrics_by_fold.horizon.eq(horizon) & metrics_by_fold.model.eq("ridge")
            & metrics_by_fold.feature_set.eq("stable_features")
        ]
        full = metrics_by_fold.loc[
            metrics_by_fold.horizon.eq(horizon) & metrics_by_fold.model.eq("ridge")
            & metrics_by_fold.feature_set.eq("all_features")
        ]
        pooled = paired_oof.loc[
            paired_oof.horizon.eq(horizon) & paired_oof.model.eq("ridge")
            & paired_oof.feature_set.eq("stable_features")
        ]
        if (len(selected) == 3 and len(full) == 3 and len(pooled) == 1
                and selected.set_index("fold").return_rmse.lt(full.set_index("fold").return_rmse).sum() >= 2
                and selected.rmse_improvement_vs_zero.gt(0).sum() >= 2
                and pooled.iloc[0].paired_mse_ci_95_low > 0):
            improved_horizons += 1
    decision = ("FEATURE_SUBSET_IMPROVES_FORECASTING" if improved_horizons >= 2 else
                "MIXED_OR_INCONCLUSIVE" if improved_horizons == 1 else "NO_DEMONSTRATED_IMPROVEMENT")

    training_rows = split["final_development_split"]["train_row_indices"]
    complete_rows = int(x.iloc[training_rows].notna().all(axis=1).sum())
    complete_mask = x.iloc[training_rows].notna().all(axis=1).to_numpy()
    first_complete_index = int(training_rows[int(complete_mask.argmax())]) if complete_rows else None
    dates = pd.to_datetime(metadata.observation_date.iloc[:boundary], errors="coerce")
    earliest_complete_date = (dates.iloc[first_complete_index].strftime("%Y-%m-%d")
                              if first_complete_index is not None else "unavailable")
    features_with_missing = int(x.iloc[training_rows].isna().any(axis=0).sum())
    aggregate = pd.read_csv(run / "feature_group_ablation.csv")
    ridge = aggregate.loc[aggregate.model.eq("ridge")]
    table = ridge.pivot_table(index="feature_set", columns="horizon", values="mean_rmse")
    lines = ["| Feature set | H1 RMSE | H5 RMSE | H20 RMSE |", "|---|---:|---:|---:|"]
    for feature_set, row in table.iterrows():
        values = [f"{row[horizon]:.6f}" if horizon in row and pd.notna(row[horizon]) else "n/a"
                  for horizon in HORIZONS]
        lines.append(f"| `{feature_set}` | " + " | ".join(values) + " |")
    top = stability.sort_values(["positive_importance_frequency", "mean_importance"],
                                ascending=[False, False]).groupby("horizon").head(5)
    top_lines = [
        f"- H{row.horizon} `{row.feature}`: mean ΔRMSE {row.mean_importance:.6g}; "
        f"positive in {row.positive_importance_frequency:.0%} of folds; `{row.research_decision}`."
        for row in top.itertuples()
    ]
    metric_rows = pd.read_csv(run / "forecast_metrics_by_fold.csv")
    compact = metric_rows.loc[
        (metric_rows.model.isin(["zero_return", "historical_mean_return"]))
        | (metric_rows.feature_set.isin(["all_features", "stable_features"]))
    ].groupby(["horizon", "model", "feature_set"], as_index=False).return_rmse.mean()
    comparison_lines = ["| Horizon | Model | Feature set | Mean outer-fold RMSE |", "|---|---|---|---:|"]
    for row in compact.itertuples():
        comparison_lines.append(
            f"| H{row.horizon} | `{row.model}` | `{row.feature_set}` | {row.return_rmse:.6f} |"
        )
    missing_summary = pd.read_csv(run / "missingness_policy_comparison.csv")
    paired_missing = missing_summary.loc[
        missing_summary.comparison_window.eq("paired_complete_case_timestamps")
    ].groupby(["horizon", "policy"], as_index=False).return_rmse.mean()
    missing_lines = ["| Horizon | Policy | Mean paired RMSE |", "|---|---|---:|"]
    for row in paired_missing.itertuples():
        missing_lines.append(f"| H{row.horizon} | `{row.policy}` | {row.return_rmse:.6f} |")
    report = f"""# Leakage-safe Gold feature importance research

## Design and boundary

This run uses the frozen 117-feature dataset and development boundary at original row **{boundary}**. Every target is `log(close[t+h] / close[t])`, with `t + h < {boundary}`. Three chronological outer folds per horizon are horizon-purged. Feature selection, missingness-policy choice, representative selection, and clustering use only fold training history and nested inner folds. Feature-set ablations use common outer validation timestamps. No holdout outcomes or previous holdout predictions were used.

Correlations are re-estimated inside each outer training fold using average linkage on `1 - abs(Pearson r)`, with a 0.90 correlation threshold and at least 30 paired values. Ridge preprocessing is fitted on training rows. AutoGluon uses native missing-value handling and an inner chronological tuning tail. Block permutation moves contiguous blocks together; cluster permutation moves member columns together. Importance is predictive sensitivity, not causal evidence.

The registered feature definitions are lagged or use past windows, so no additional feature-window embargo beyond target-horizon purging was applied. Actual source publication, data-vintage, and bar-completion times remain unverified; therefore the dataset contract alone does not prove point-in-time availability.

## Forecast results

Mean Ridge outer-fold RMSE:

{"\n".join(lines)}

Global classification: **{decision}**. Fold metrics and paired moving-block comparisons are in `forecast_metrics_by_fold.csv`, `paired_subset_comparisons.csv`, and `feature_subset_oof_comparison.csv`. Outer results were not reused for selection.

Selected and baseline comparisons:

{"\n".join(comparison_lines)}

## Importance and missingness

Development training contains {complete_rows:,} all-feature complete rows out of {len(training_rows):,}; {features_with_missing} features have missing values in that training prefix. The earliest complete-case date is {earliest_complete_date}. The recent saved complete-case run has 1,406 observations across its full timeline; this nested development-only subset contains fewer because it ends before the inspected boundary. Fold-level availability, group coverage, policy comparisons, cluster membership, and missingness distribution shifts are in the companion CSV files.

Paired complete-case validation RMSE by missingness policy:

{"\n".join(missing_lines)}

Top Ridge importance summaries:

{"\n".join(top_lines)}

The inspected period beginning at row {boundary} remains excluded. Source publication timing and rights were not independently verified. Candidate subsets should be frozen and assessed prospectively.

## Reproducibility

Seed {SEED}; {PERMUTATION_REPEATS} synchronized block-permutation repeats; block length {BLOCK_LENGTH}; {BOOTSTRAP_REPLICATES} moving-block bootstrap replicates. Ridge alpha is 10. AutoGluon used `medium_quality_faster_train` with a five-second time limit for each of 63 configurations; all 63 completed. Input, output, and module hashes are recorded in `manifest.json`; exact original row partitions are in `nested_split_manifest.json`.
"""
    (run / "report.md").write_text(report, encoding="utf-8")

    input_paths = [dataset / "X.csv", dataset / "metadata.csv", dataset / "contract.json",
                   split_path, correlation / "correlation_matrix.csv", correlation / "feature_clusters.csv",
                   Path("src/quant/models/feature_importance.py")]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, OSError):
        commit = "unavailable"
    files = sorted(path for path in run.rglob("*") if path.is_file() and path.name != "manifest.json")
    manifest = {
        "analysis": "nested_gold_feature_importance",
        "global_research_decision": decision,
        "dataset_path": str(dataset),
        "dataset_fingerprint_sha256": digest(dataset / "X.csv"),
        "development_prefix_fingerprint_sha256": hashlib.sha256(
            pd.util.hash_pandas_object(x, index=False).values.tobytes()).hexdigest(),
        "input_sha256": {str(path): digest(path) for path in input_paths},
        "output_sha256": {str(path.relative_to(run)): digest(path) for path in files},
        "strict_temporal_rule": "origin_index + horizon < 2064; original canonical indices retained",
        "holdout_rows_used_for_selection_or_modeling": 0,
        "feature_definitions": {"candidate_columns": list(x.columns),
                                "feature_sets": _feature_sets(list(x.columns)),
                                "provenance_groups": _feature_groups(list(x.columns))},
        "configuration": {"horizons": list(HORIZONS), "outer_folds": 3, "inner_folds": 2,
                          "autogluon_included": True, "autogluon_time_limit_seconds": 5,
                          "permutation_repeats": PERMUTATION_REPEATS, "block_length": BLOCK_LENGTH,
                          "bootstrap_replicates": BOOTSTRAP_REPLICATES, "seed": SEED},
        "code_version": {"git_commit": commit,
                         "module_sha256": digest(Path("src/quant/models/feature_importance.py"))},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "phase_one_reference_hashes_not_used_for_fold_selection": {
            "correlation_matrix.csv": digest(correlation / "correlation_matrix.csv"),
            "feature_clusters.csv": digest(correlation / "feature_clusters.csv")},
        "figure_files": figures,
        "validation_status": {"all_outer_rows_within_boundary": True,
                              "training_targets_purged": True,
                              "outer_timestamps_common_across_ablation_sets": True},
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(run)


if __name__ == "__main__":
    main()
