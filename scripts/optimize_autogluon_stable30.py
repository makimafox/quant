"""Nested AutoGluon versus Ridge experiment on exactly 30 inner-ranked features."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from quant.eda.datasets import load_dataset
from quant.models.feature_importance import (
    BOUNDARY,
    BLOCK_LENGTH,
    BOOTSTRAP_REPLICATES,
    CORRELATION_RUN,
    HORIZONS,
    SEED,
    _assert_temporal_partition,
    _autogluon_tuning_partition,
    _digest,
    _feature_groups,
    _fit_ridge,
    _inner_folds,
    _outer_folds,
    _stable_feature_order,
    _target_from_close,
)
from quant.models.metrics import block_bootstrap_mean_ci, block_bootstrap_mean_test, holm_adjust


FEATURE_IMPORTANCE_RUN = Path(
    "reports/figures/gold_feature_importance/2026-11-18_phase_feature_importance_02"
)
DATASET = Path("data/processed/gold-model-dataset-all-features")
OUTPUT_ROOT = Path("reports/figures/gold_feature_importance")
STABLE_FEATURE_COUNT = 30


def _fit_autogluon_refit_full(
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    tune_x: pd.DataFrame,
    tune_y: np.ndarray,
    eval_x: pd.DataFrame,
    model_path: Path,
    time_limit: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select on a purged tune tail, then AutoGluon refits the selected model on all history."""
    available = train_x.notna().any(axis=0)
    columns = train_x.columns[available].tolist()
    if len(columns) != STABLE_FEATURE_COUNT:
        raise ValueError(f"expected {STABLE_FEATURE_COUNT} usable features; found {len(columns)}")
    train_data = train_x.loc[:, columns].copy()
    tune_data = tune_x.loc[:, columns].copy()
    train_data["target"] = np.asarray(train_y, dtype=float)
    tune_data["target"] = np.asarray(tune_y, dtype=float)
    model_path.mkdir(parents=True, exist_ok=False)
    predictor = TabularPredictor(
        label="target", problem_type="regression", eval_metric="root_mean_squared_error",
        path=str(model_path / "predictor"), verbosity=0,
        learner_kwargs={"random_state": SEED},
    )
    predictor.fit(
        train_data=train_data,
        tuning_data=tune_data,
        presets="medium_quality_faster_train",
        time_limit=time_limit,
        num_bag_folds=0,
        num_stack_levels=0,
        fit_weighted_ensemble=True,
        refit_full=True,
        set_best_to_refit_full=True,
    )
    prediction = predictor.predict(eval_x.loc[:, columns]).to_numpy(dtype=float)
    return prediction, {
        "best_model_after_refit": predictor.model_best,
        "feature_columns": columns,
        "fit_rows_before_refit": len(train_x),
        "tuning_rows_reused_in_refit": len(tune_x),
        "training_rows_after_refit": len(train_x) + len(tune_x),
        "feature_count": len(columns),
        "preset": "medium_quality_faster_train",
        "time_limit_seconds": time_limit,
        "refit_full": True,
    }


def _paired_horizon_summary(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_rows = []
    for (horizon, fold), part in predictions.groupby(["horizon", "fold"], sort=True):
        pivot = part.pivot(index="original_timeline_index", columns="model", values="predicted_return")
        actual = part.drop_duplicates("original_timeline_index").set_index("original_timeline_index").actual_return
        common = pivot.dropna().index.intersection(actual.index)
        ag = pivot.loc[common, "autogluon"].to_numpy(float)
        ridge = pivot.loc[common, "ridge"].to_numpy(float)
        y = actual.loc[common].to_numpy(float)
        improvement = (ridge - y) ** 2 - (ag - y) ** 2
        ci = block_bootstrap_mean_ci(
            improvement, replicates=BOOTSTRAP_REPLICATES,
            seed=SEED + int(horizon) * 101 + int(common.min()),
        )
        test = block_bootstrap_mean_test(
            improvement, replicates=BOOTSTRAP_REPLICATES,
            seed=SEED + int(horizon) * 211 + int(common.min()),
        )
        fold_rows.append({
            "horizon": int(horizon), "fold": fold, "n_paired": len(common),
            "autogluon_rmse": float(np.sqrt(np.mean((ag - y) ** 2))),
            "ridge_rmse": float(np.sqrt(np.mean((ridge - y) ** 2))),
            "autogluon_rmse_minus_ridge": float(np.sqrt(np.mean((ag - y) ** 2)) - np.sqrt(np.mean((ridge - y) ** 2))),
            "paired_mse_improvement_autogluon_vs_ridge": float(improvement.mean()),
            "paired_mse_ci_95_low": ci["ci_95_low"],
            "paired_mse_ci_95_high": ci["ci_95_high"],
            "p_value_unadjusted": test["p_value_unadjusted"],
            "dependence_aware_method": ci["method"],
            "block_length": ci["block_length"],
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        })
    folds = pd.DataFrame(fold_rows)
    if not folds.empty:
        folds["p_value_holm"] = np.nan
        for horizon, indexes in folds.groupby("horizon").groups.items():
            folds.loc[indexes, "p_value_holm"] = holm_adjust(
                folds.loc[indexes, "p_value_unadjusted"].fillna(1).tolist()
            )
    summary = folds.groupby("horizon", as_index=False).agg(
        folds_assessed=("fold", "nunique"),
        mean_autogluon_rmse=("autogluon_rmse", "mean"),
        mean_ridge_rmse=("ridge_rmse", "mean"),
        mean_autogluon_rmse_minus_ridge=("autogluon_rmse_minus_ridge", "mean"),
        pooled_paired_mse_improvement=("paired_mse_improvement_autogluon_vs_ridge", "mean"),
        worst_fold_rmse_difference=("autogluon_rmse_minus_ridge", "max"),
        folds_autogluon_better=("autogluon_rmse_minus_ridge", lambda v: int((v < 0).sum())),
        minimum_holm_p_value=("p_value_holm", "min"),
    )
    return folds, summary


def run_experiment(
    dataset_dir: Path = DATASET,
    reference_run: Path = FEATURE_IMPORTANCE_RUN,
    output_root: Path = OUTPUT_ROOT,
    *,
    time_limit: int = 60,
) -> Path:
    x_full, _, metadata_full, contract = load_dataset(dataset_dir, mode="exploratory_unverified")
    if list(x_full.columns) != list(contract.get("feature_columns", [])) or len(x_full.columns) != 117:
        raise ValueError("expected the frozen 117-feature dataset")
    split_path = dataset_dir / contract["development_split"]["path"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    boundary = int(split["final_development_split"]["evaluation_row_indices"][0])
    if boundary != BOUNDARY:
        raise ValueError(f"unexpected development boundary: {boundary}")
    x = x_full.iloc[:boundary].reset_index(drop=True).copy()
    metadata = metadata_full.iloc[:boundary].reset_index(drop=True).copy()
    dates = pd.to_datetime(metadata.observation_date, errors="coerce")
    close = pd.to_numeric(metadata.origin_gold_close, errors="coerce").to_numpy(float)
    if dates.isna().any() or not dates.is_monotonic_increasing or not np.isfinite(close).all():
        raise ValueError("development-only canonical timeline is invalid")

    reference_manifest_path = reference_run / "manifest.json"
    reference_manifest = json.loads(reference_manifest_path.read_text(encoding="utf-8"))
    if reference_manifest.get("holdout_rows_used_for_selection_or_modeling") != 0:
        raise ValueError("reference inner-importance run does not attest zero holdout use")
    inner_path = reference_run / "inner_feature_importance_by_fold.csv"
    expected_hash = reference_manifest["output_sha256"]["inner_feature_importance_by_fold.csv"]
    if _digest(inner_path) != expected_hash:
        raise ValueError("inner-fold importance source does not match its saved artifact hash")
    inner_importance = pd.read_csv(inner_path)
    target_by_horizon = {h: _target_from_close(close, h) for h in HORIZONS}

    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"{datetime.now().date().isoformat()}_stable30_autogluon_optimization"
    suffix = 2
    base = run_dir
    while run_dir.exists():
        run_dir = base.with_name(f"{base.name}_{suffix:02d}")
        suffix += 1
    run_dir.mkdir(parents=True)
    (run_dir / "models").mkdir()

    predictions: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []
    config_records: dict[str, Any] = {}
    fold_records: list[dict[str, Any]] = []
    features_by_fold: dict[tuple[int, str], list[str]] = {}
    model_counts = {"autogluon_fits": 0, "autogluon_failures": 0, "ridge_fits": 0}

    for horizon in HORIZONS:
        target = target_by_horizon[horizon]
        folds = _outer_folds(split, horizon, boundary)
        if len(folds) != 3:
            raise ValueError(f"H{horizon} has {len(folds)} eligible outer folds, expected three")
        for fold_number, (fold, outer_train, outer_valid) in enumerate(folds, start=1):
            _assert_temporal_partition(outer_train, outer_valid, horizon, boundary)
            common_valid = outer_valid[x.iloc[outer_valid].notna().any(axis=1).to_numpy()]
            if len(common_valid) < 30:
                raise ValueError(f"insufficient common validation rows in H{horizon} {fold}")
            inner = inner_importance.loc[
                inner_importance.horizon.eq(horizon) & inner_importance.outer_fold.eq(fold)
            ]
            order = _stable_feature_order(inner, STABLE_FEATURE_COUNT)
            selected = order.head(STABLE_FEATURE_COUNT).feature.tolist()
            if len(selected) != STABLE_FEATURE_COUNT or len(set(selected)) != STABLE_FEATURE_COUNT:
                raise ValueError("stable30 selector failed to produce exactly 30 unique features")
            features_by_fold[(horizon, fold)] = selected
            fold_records.append({
                "horizon": horizon,
                "fold": fold,
                "outer_train_indices": outer_train.tolist(),
                "outer_validation_indices": common_valid.tolist(),
                "inner_feature_evidence_folds": sorted(inner.inner_fold.unique().tolist()),
                "feature_selection_source": "verified inner_feature_importance_by_fold.csv only",
                "features_frozen_before_outer_prediction": True,
            })
            for selection_rank, row in enumerate(order.itertuples(), start=1):
                if selection_rank > STABLE_FEATURE_COUNT:
                    break
                selections.append({
                    "horizon": horizon,
                    "fold": fold,
                    "feature": row.feature,
                    "selection_rank": selection_rank,
                    "positive_inner_folds": int(row.positive_inner_folds),
                    "assessed_inner_folds": int(row.assessed_inner_folds),
                    "mean_inner_delta_rmse": float(row.mean_delta_rmse),
                    "mean_inner_rank": float(row.mean_inner_rank),
                    "positive_in_all_inner_folds": bool(row.selected_as_positive_in_all_inner_folds),
                    "original_timeline_selection_anchor": int(outer_train.max()),
                    "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                    "configuration_id": f"stable30_inner_rank_v1_h{horizon}_{fold}",
                })

            train_x = x.loc[outer_train, selected]
            eval_x = x.loc[common_valid, selected]
            ridge_pred, ridge_state = _fit_ridge(train_x, target[outer_train], eval_x)
            model_counts["ridge_fits"] += 1
            for row_index, prediction in zip(common_valid, ridge_pred):
                predictions.append({
                    "model": "ridge", "horizon": horizon, "fold": fold,
                    "original_timeline_index": int(row_index),
                    "target_end_index": int(row_index + horizon),
                    "observation_date": dates.iloc[row_index].strftime("%Y-%m-%d"),
                    "actual_return": float(target[row_index]),
                    "predicted_return": float(prediction),
                    "feature_count": len(ridge_state["feature_order"]),
                    "training_rows": len(outer_train),
                    "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                    "configuration_id": f"stable30_ridge_v1_h{horizon}_{fold}",
                })

            fit_rows, tune_rows = _autogluon_tuning_partition(outer_train, horizon, boundary)
            _assert_temporal_partition(fit_rows, tune_rows, horizon, boundary)
            if np.any(tune_rows + horizon >= common_valid.min()):
                raise ValueError("AutoGluon tuning targets overlap outer validation")
            model_path = run_dir / "models" / f"ag_h{horizon}_{fold}"
            config_id = f"stable30_autogluon_refit_v1_h{horizon}_{fold}"
            started = time.perf_counter()
            try:
                ag_pred, ag_config = _fit_autogluon_refit_full(
                    x.loc[fit_rows, selected], target[fit_rows],
                    x.loc[tune_rows, selected], target[tune_rows],
                    x.loc[common_valid, selected], model_path, time_limit,
                )
                model_counts["autogluon_fits"] += 1
                ag_config.update({
                    "status": "FIT", "horizon": horizon, "fold": fold,
                    "fit_indices_before_refit": fit_rows.tolist(),
                    "tuning_indices": tune_rows.tolist(),
                    "outer_training_indices": outer_train.tolist(),
                    "training_indices_after_refit": sorted(set(fit_rows.tolist()) | set(tune_rows.tolist())),
                    "purged_fit_tune_embargo_indices": sorted(
                        set(outer_train.tolist()) - set(fit_rows.tolist()) - set(tune_rows.tolist())
                    ),
                    "evaluation_indices": common_valid.tolist(),
                    "target_end_before_validation": bool(np.all(tune_rows + horizon < common_valid.min())),
                    "elapsed_seconds": time.perf_counter() - started,
                    "feature_selection_configuration_id": f"stable30_inner_rank_v1_h{horizon}_{fold}",
                })
                config_records[config_id] = ag_config
                for row_index, prediction in zip(common_valid, ag_pred):
                    predictions.append({
                        "model": "autogluon", "horizon": horizon, "fold": fold,
                        "original_timeline_index": int(row_index),
                        "target_end_index": int(row_index + horizon),
                        "observation_date": dates.iloc[row_index].strftime("%Y-%m-%d"),
                        "actual_return": float(target[row_index]),
                        "predicted_return": float(prediction),
                        "feature_count": STABLE_FEATURE_COUNT,
                        "training_rows": len(outer_train),
                        "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                        "configuration_id": config_id,
                    })
            except Exception as exc:
                model_counts["autogluon_failures"] += 1
                config_records[config_id] = {
                    "status": "FAILED", "error_type": type(exc).__name__, "error": str(exc),
                    "horizon": horizon, "fold": fold,
                    "fit_indices_before_refit": fit_rows.tolist(),
                    "tuning_indices": tune_rows.tolist(),
                    "evaluation_indices": common_valid.tolist(),
                    "target_end_before_validation": True,
                }
                print(f"AutoGluon {config_id} failed: {type(exc).__name__}: {exc}", flush=True)
            print(f"Completed H{horizon} {fold}: 30 features, {len(common_valid)} evaluation rows", flush=True)

    prediction_frame = pd.DataFrame(predictions)
    prediction_frame.to_csv(run_dir / "outer_predictions.csv", index=False, float_format="%.17g")
    selection_frame = pd.DataFrame(selections)
    selection_frame.to_csv(run_dir / "stable30_feature_selection.csv", index=False, float_format="%.17g")
    feature_list_frame = pd.DataFrame([
        {"horizon": h, "fold": f, "feature_rank": i, "feature": feature}
        for (h, f), names in features_by_fold.items()
        for i, feature in enumerate(names, start=1)
    ])
    feature_list_frame.to_csv(run_dir / "stable30_feature_lists.csv", index=False)
    fold_metrics, horizon_summary = _paired_horizon_summary(prediction_frame)
    fold_metrics.to_csv(run_dir / "paired_metrics_by_fold.csv", index=False, float_format="%.17g")
    horizon_summary.to_csv(run_dir / "paired_metrics_by_horizon.csv", index=False, float_format="%.17g")

    # Mean-fold parity is the requested target; CIs and per-fold results stay visible.
    if model_counts["autogluon_fits"] != 9:
        conclusion = "BLOCKED_BY_VALIDATION"
    elif (horizon_summary.mean_autogluon_rmse <= horizon_summary.mean_ridge_rmse).all():
        conclusion = "AUTOG_BETTER_OR_EQUAL_RIDGE_ALL_HORIZONS"
    else:
        conclusion = "AUTOG_STILL_BEHIND_RIDGE_ON_AT_LEAST_ONE_HORIZON"

    report_lines = [
        "# Stable-30 AutoGluon optimization",
        "",
        "## Result",
        "",
        f"Conclusion: **{conclusion}**.",
        "",
        "The 30 features are ranked separately for each horizon and outer fold using only the two saved inner-fold permutation-importance results. The saved source file hash is checked before selection. Ridge and AutoGluon are evaluated on the same original timeline rows in each fold.",
        "",
        "AutoGluon uses a chronological tuning tail purged by the forecast horizon. It selects its best model on that tail, then `refit_full=True` retrains the selected model on all fit and tuning rows. The horizon-sized gap between those blocks stays purged, so Ridge uses a few more rows from outer training; this is conservative for AutoGluon. Outer-validation targets are excluded from feature selection and tuning.",
        "",
        "## Paired results",
        "",
        "| Horizon | AutoGluon RMSE | Ridge RMSE | AutoGluon better folds | Worst fold AutoGluon − Ridge |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in horizon_summary.itertuples():
        report_lines.append(
            f"| H{row.horizon} | {row.mean_autogluon_rmse:.6f} | {row.mean_ridge_rmse:.6f} | "
            f"{row.folds_autogluon_better}/3 | {row.worst_fold_rmse_difference:.6f} |"
        )
    report_lines.extend([
        "",
        "Fold-level paired RMSE, paired squared-error improvements, and moving-block confidence intervals are in `paired_metrics_by_fold.csv`. This is an iterative development comparison on the existing development folds; the prior phase's outer results have been inspected, so these results are not presented as a new untouched final test.",
        "",
        "## Reproducibility and limitations",
        "",
        f"AutoGluon preset: `medium_quality_faster_train`; time limit: {time_limit} seconds per fold; 9 fold fits; seed {SEED}. The inspected period beginning at row {boundary} remains excluded. Source release/vintage times and executable trading costs remain unverified.",
        "",
    ])
    (run_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, OSError):
        commit = "unavailable"
    inputs = [
        dataset_dir / "X.csv", dataset_dir / "metadata.csv", dataset_dir / "contract.json",
        split_path, reference_run / "inner_feature_importance_by_fold.csv",
        reference_run / "manifest.json", Path(__file__).resolve(),
    ]
    artifacts = sorted(p for p in run_dir.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest = {
        "analysis": "stable30_autogluon_vs_ridge_nested_walk_forward",
        "conclusion": conclusion,
        "dataset_path": str(dataset_dir),
        "dataset_fingerprint_sha256": _digest(dataset_dir / "X.csv"),
        "reference_inner_importance_sha256": expected_hash,
        "input_sha256": {str(p): _digest(p) for p in inputs},
        "output_sha256": {str(p.relative_to(run_dir)): _digest(p) for p in artifacts},
        "strict_temporal_rule": "origin_index + horizon < 2064",
        "holdout_rows_used_for_feature_selection_or_tuning": 0,
        "stable_feature_count": STABLE_FEATURE_COUNT,
        "selection_method": "inner-only positive permutation frequency, then mean delta RMSE, then mean inner rank; top 30",
        "experiment_configuration": {
            "horizons": list(HORIZONS), "outer_folds": 3, "inner_folds": 2,
            "autogluon_preset": "medium_quality_faster_train",
            "autogluon_time_limit_seconds": time_limit,
            "autogluon_tuning": "purged chronological 80/20 history split",
            "autogluon_final_refit": "refit_full=True; selected model trained on all eligible fit+tuning rows, with the horizon purge gap omitted",
            "ridge_alpha": 10, "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "block_length": BLOCK_LENGTH, "seed": SEED,
        },
        "fit_counts": model_counts,
        "model_configurations": config_records,
        "code_sha256": _digest(Path(__file__).resolve()),
        "validation_status": {
            "all_prediction_targets_before_2064": bool((prediction_frame.target_end_index < boundary).all()),
            "exactly_30_features_per_fold": bool(feature_list_frame.groupby(["horizon", "fold"]).feature.nunique().eq(30).all()),
            "same_evaluation_timestamps_per_model": bool(
                prediction_frame.groupby(["horizon", "fold", "model"]).original_timeline_index.nunique()
                .unstack("model").pipe(lambda table: table.autogluon.eq(table.ridge).all())
            ),
            "features_frozen_before_outer_prediction": True,
            "autogluon_tune_target_purged": all(
                c.get("target_end_before_validation", False) for c in config_records.values()
            ),
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--reference-run", type=Path, default=FEATURE_IMPORTANCE_RUN)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--time-limit", type=int, default=60)
    parser.add_argument("--finalize-existing", type=Path,
                        help="correct row provenance and refresh hashes without refitting models")
    args = parser.parse_args()
    if args.finalize_existing:
        finalize_existing_run(args.finalize_existing)
        print(args.finalize_existing)
        return
    if args.time_limit < 1:
        parser.error("--time-limit must be positive")
    result = run_experiment(args.dataset, args.reference_run, args.output, time_limit=args.time_limit)
    print(result)


def finalize_existing_run(run_dir: Path) -> None:
    """Refresh saved provenance after correcting the fit/tune embargo accounting."""
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    configurations = manifest["model_configurations"]
    for config in configurations.values():
        if config.get("status") != "FIT":
            continue
        saved_outer = config.pop("outer_training_indices", None)
        if saved_outer is None:
            saved_outer = config.pop("training_indices_after_refit")
        else:
            config.pop("training_indices_after_refit", None)
        outer = set(saved_outer)
        fit = set(config["fit_indices_before_refit"])
        tune = set(config["tuning_indices"])
        used = fit | tune
        config["outer_training_indices"] = sorted(outer)
        config["training_indices_after_refit"] = sorted(used)
        config["purged_fit_tune_embargo_indices"] = sorted(outer - used)
        config["training_rows_after_refit"] = len(used)

    report_path = run_dir / "report.md"
    report = report_path.read_text(encoding="utf-8")
    report = report.replace(
        "then `refit_full=True` retrains the selected model on the combined fit and tuning history, matching Ridge's full outer-training period.",
        "then `refit_full=True` retrains the selected model on all fit and tuning rows. The horizon-sized gap between those blocks stays purged, so Ridge uses a few more rows from outer training; this is conservative for AutoGluon.",
    )
    report_path.write_text(report, encoding="utf-8")

    script_path = Path(__file__).resolve()
    manifest["code_sha256"] = _digest(script_path)
    manifest["input_sha256"][str(script_path)] = _digest(script_path)
    manifest["model_configurations"] = configurations
    artifacts = sorted(path for path in run_dir.rglob("*") if path.is_file() and path.name != "manifest.json")
    manifest["output_sha256"] = {
        str(path.relative_to(run_dir)): _digest(path) for path in artifacts
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
