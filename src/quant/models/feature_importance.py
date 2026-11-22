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

import numpy as np
import pandas as pd
from quant.eda.datasets import load_dataset
from quant.features.gold import (
    GOLD_CORE_FEATURES,
    GOLD_COT_FEATURES,
    GOLD_CROSS_ASSET_FEATURES,
    GOLD_FEATURE_COLUMNS,
    GOLD_MACRO_FEATURES,
)
from quant.models.feature_correlation import (
    _cluster as _cluster,
)
from quant.models.selection.correlation import (
    _correlation_clusters as _correlation_clusters,
    _feature_groups,
    _pair_table as _pair_table,
)
from quant.evaluation.metrics import (
    block_bootstrap_mean_ci as block_bootstrap_mean_ci,
    block_bootstrap_mean_test,
    holm_adjust,
)
from quant.models.selection.data import load_research_data
from quant.models.selection.nested import (
    inner_selection as _nested_inner_selection,
    select_missingness_policy,
)
from quant.models.selection.ranking import (
    choose_representatives as _choose_representatives,  # noqa: F401
    select_stable_features as _select_stable_features,  # noqa: F401
    stable_feature_order as _stable_feature_order,  # noqa: F401
)
from quant.models.selection.permutation import (
    BLOCK_LENGTH as BLOCK_LENGTH,
    PERMUTATION_REPEATS as PERMUTATION_REPEATS,
    _block_order as _block_order,
    _permutation_importance as _permutation_importance,
    _permute_columns as _permute_columns,
)
from quant.models.selection.evidence import (
    BOOTSTRAP_REPLICATES,
    SEED,
    _attach_importance_uncertainty,
    _feature_importance_stability,
    _paired_error_evidence,
    _paired_oof_comparison,
    _paired_subset_comparison,
    _rmse,
)
from quant.models.reporting.feature_importance import (
    _cluster_fold_stability,
    _missingness_distribution_shift,
    _plot_heatmap as _plot_heatmap,
    _prediction_correlation,
    _save_figure as _save_figure,
    _write_figures as _render_feature_importance_figures,
    write_research_report as _write_research_report,
)


DATASET = Path("data/processed/gold-model-dataset-all-features")
CORRELATION_RUN = Path(
    "reports/figures/gold_feature_correlation/2026-11-18_phase_feature_correlation_03"
)
OUTPUT_ROOT = Path("reports/figures/gold_feature_importance")
BOUNDARY = 2064
HORIZONS = (1, 5, 20)
CORRELATION_THRESHOLD = 0.90
INNER_PERMUTATION_REPEATS = 3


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
) -> dict[str, list[str]]:
    """Compatibility entry point using this runner's frozen feature settings."""
    return _render_feature_importance_figures(
        run_dir,
        importance,
        cluster_stability,
        metrics,
        aggregate,
        missingness,
        stability,
        stable_frequency,
        membership,
        split_records,
        boundary=BOUNDARY,
        horizons=HORIZONS,
        gold_feature_columns=list(GOLD_FEATURE_COLUMNS),
    )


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
    train: np.ndarray,
    validation: np.ndarray,
    horizon: int,
    boundary: int,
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


def _inner_folds(
    outer_train: np.ndarray, horizon: int
) -> list[tuple[str, np.ndarray, np.ndarray]]:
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


def _outer_folds(
    split: dict[str, Any], horizon: int, boundary: int
) -> list[tuple[str, np.ndarray, np.ndarray]]:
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
    outer_train: np.ndarray,
    horizon: int,
    boundary: int,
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
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    predict_x: pd.DataFrame,
    *,
    alpha: float = 10.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit median imputation and standardization on training rows only."""
    train = train_x.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    predict = (
        predict_x.reindex(columns=train.columns)
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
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
        "feature_order": list(train.columns),
        "median": median.tolist(),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coefficients": coefficients.tolist(),
        "alpha": alpha,
        "fit_rows": len(train_x),
        "available_feature_count": train.shape[1],
    }


def _predict_ridge(state: dict[str, Any], features: pd.DataFrame) -> np.ndarray:
    columns = state["feature_order"]
    data = (
        features.reindex(columns=columns)
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(float)
    )
    median = np.asarray(state["median"], float)
    data = np.where(np.isfinite(data), data, median)
    data = (data - np.asarray(state["mean"])) / np.asarray(state["scale"])
    design = np.column_stack([np.ones(len(data)), data])
    return design @ np.asarray(state["coefficients"], float)


def _metric_record(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    error = predicted - actual
    actual_sd = float(np.std(actual, ddof=1)) if len(actual) > 1 else 0.0
    pred_sd = float(np.std(predicted, ddof=1)) if len(predicted) > 1 else 0.0
    correlation = (
        float(np.corrcoef(actual, predicted)[0, 1])
        if len(actual) > 1 and pred_sd > 0 and actual_sd > 0
        else float("nan")
    )
    return {
        "n": int(len(actual)),
        "return_rmse": _rmse(actual, predicted),
        "return_mae": float(np.mean(np.abs(error))),
        "forecast_correlation": correlation,
        "directional_accuracy": float(np.mean(np.sign(actual) == np.sign(predicted))),
        "always_positive_directional_accuracy": float(np.mean(actual > 0)),
        "prediction_bias": float(np.mean(error)),
        "forecast_std": pred_sd,
        "actual_return_std": actual_sd,
        "forecast_to_actual_dispersion_ratio": pred_sd / actual_sd
        if actual_sd > 0
        else float("nan"),
        "prediction_stability_std": pred_sd,
    }


def _feature_sets(columns: list[str]) -> dict[str, list[str]]:
    _feature_groups(columns)
    silver = [name for name in columns if name.startswith("silver_")]
    market = [name for name in columns if name.startswith("market_")]
    silver_cross = [
        name
        for name in GOLD_CROSS_ASSET_FEATURES
        if "silver" in name and name in columns
    ]
    market_cross = [
        name
        for name in GOLD_CROSS_ASSET_FEATURES
        if name not in silver_cross
        and "gold_minus_sp500" not in name
        and name in columns
    ]
    macro_cot = [
        name for name in (*GOLD_MACRO_FEATURES, *GOLD_COT_FEATURES) if name in columns
    ]
    all_gold = list(GOLD_FEATURE_COLUMNS)
    sets = {
        "gold_only": [name for name in GOLD_CORE_FEATURES if name in columns],
        "gold_silver": [*GOLD_CORE_FEATURES, *silver_cross, *silver],
        "gold_market": [*GOLD_CORE_FEATURES, *market_cross, *market],
        "gold_macro_cot": [*GOLD_CORE_FEATURES, *macro_cot],
        "all_features": all_gold + silver + market,
    }
    for name in sets:
        sets[name] = list(
            dict.fromkeys(column for column in sets[name] if column in columns)
        )
    if set(sets["all_features"]) != set(columns) or any(
        not sets[name] for name in sets
    ):
        raise ValueError("feature set definitions do not cover the frozen dataset")
    return sets


def _group_for_features(columns: list[str]) -> dict[str, str]:
    groups = _feature_groups(columns)
    return {feature: group for group, names in groups.items() for feature in names}


def _inner_selection(
    train_x: pd.DataFrame,
    target: np.ndarray,
    train_rows: np.ndarray,
    feature_sets: dict[str, list[str]],
    all_features: list[str],
    horizon: int,
    boundary: int,
    *,
    seed: int,
) -> tuple[
    list[str], list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]
]:
    """Compatibility wrapper retaining the experiment module's patch points."""
    return _nested_inner_selection(
        train_x,
        target,
        train_rows,
        feature_sets,
        all_features,
        horizon,
        boundary,
        seed=seed,
        inner_folds=_inner_folds,
        assert_partition=_assert_temporal_partition,
        fit_ridge=_fit_ridge,
        predict_ridge=_predict_ridge,
        rmse=_rmse,
        correlation_clusters=_correlation_clusters,
        feature_groups=_feature_groups,
        permute_columns=_permute_columns,
        correlation_threshold=CORRELATION_THRESHOLD,
        permutation_repeats=INNER_PERMUTATION_REPEATS,
    )


def _select_missingness_policy(
    x: pd.DataFrame,
    target: np.ndarray,
    inner: list[tuple[str, np.ndarray, np.ndarray]],
    all_features: list[str],
) -> tuple[str, pd.DataFrame]:
    """Compatibility wrapper retaining the experiment module's fit helpers."""
    return select_missingness_policy(
        x, target, inner, all_features, fit_ridge=_fit_ridge, rmse=_rmse
    )


def _fit_autogluon(
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    tune_x: pd.DataFrame,
    tune_y: np.ndarray,
    eval_x: pd.DataFrame,
    model_dir: Path,
    time_limit: int,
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
        label="target",
        problem_type="regression",
        eval_metric="root_mean_squared_error",
        path=str(model_dir / "predictor"),
        verbosity=0,
        learner_kwargs={"random_state": SEED},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predictor.fit(
            train_data=train_data,
            tuning_data=tune_data,
            presets="medium_quality_faster_train",
            time_limit=time_limit,
            num_bag_folds=0,
            num_stack_levels=0,
        )
    predictions = predictor.predict(eval_x.loc[:, columns]).to_numpy(float)
    return predictions, predictor, columns


def _autogluon_inner_features(predictor: Any, frame: pd.DataFrame) -> np.ndarray:
    return predictor.predict(frame).to_numpy(float)


def _ensure_reference_correlation(
    reference_dir: Path, columns: list[str]
) -> dict[str, str]:
    matrix_path = reference_dir / "correlation_matrix.csv"
    clusters_path = reference_dir / "feature_clusters.csv"
    manifest_path = reference_dir / "manifest.json"
    if not all(path.is_file() for path in (matrix_path, clusters_path, manifest_path)):
        raise FileNotFoundError(
            "completed phase-one correlation outputs are required as reference material"
        )
    matrix = pd.read_csv(matrix_path, index_col=0)
    memberships = pd.read_csv(clusters_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        list(matrix.columns) != columns
        or list(matrix.index) != columns
        or len(memberships) != len(columns)
    ):
        raise ValueError(
            "phase-one correlation reference does not match the current 117-feature order"
        )
    if manifest.get("sample_window", {}).get("excluded_evaluation_rows") != 516:
        raise ValueError(
            "phase-one correlation reference has an unexpected validation boundary"
        )
    return {
        "matrix_sha256": _digest(matrix_path),
        "membership_sha256": _digest(clusters_path),
        "manifest_sha256": _digest(manifest_path),
    }


def _metric_row(
    actual: np.ndarray,
    predicted: np.ndarray,
    zero: np.ndarray,
    *,
    model: str,
    feature_set: str,
    horizon: int,
    fold: str,
    train_count: int,
    feature_count: int,
) -> dict[str, Any]:
    metrics = _metric_record(actual, predicted)
    zero_rmse = _rmse(actual, zero)
    return {
        "model": model,
        "feature_set": feature_set,
        "horizon": horizon,
        "fold": fold,
        "training_rows": train_count,
        "feature_count": feature_count,
        **metrics,
        "zero_return_rmse": zero_rmse,
        "rmse_improvement_vs_zero": zero_rmse - metrics["return_rmse"],
        "rmse_improvement_fraction_vs_zero": (zero_rmse - metrics["return_rmse"])
        / zero_rmse
        if zero_rmse
        else np.nan,
    }


def run_research(
    dataset_dir: Path = DATASET,
    correlation_dir: Path = CORRELATION_RUN,
    output_root: Path = OUTPUT_ROOT,
    *,
    include_autogluon: bool = True,
    ag_time_limit: int = 15,
) -> Path:
    """Run nested feature research and write an immutable, hash-manifested bundle."""
    research_data = load_research_data(
        dataset_dir,
        correlation_dir,
        expected_feature_count=117,
        expected_boundary=BOUNDARY,
        load_dataset=load_dataset,
        feature_groups=_feature_groups,
        feature_sets=_feature_sets,
        ensure_reference_correlation=_ensure_reference_correlation,
    )
    split_path = research_data.split_path
    split = research_data.split
    boundary = research_data.boundary
    x = research_data.features
    dates = research_data.dates
    close = research_data.close
    groups = research_data.groups
    feature_sets = research_data.feature_sets
    reference_hashes = research_data.reference_hashes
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
    selection_by_fold: dict[
        tuple[int, str], tuple[list[str], list[str], dict[str, Any]]
    ] = {}
    target_by_horizon: dict[int, np.ndarray] = {
        h: _target_from_close(close, h) for h in HORIZONS
    }
    model_counts = {"ridge_fits": 0, "autogluon_fits": 0, "autogluon_failures": 0}

    for horizon in HORIZONS:
        target = target_by_horizon[horizon]
        folds = _outer_folds(split, horizon, boundary)
        if len(folds) < 3:
            raise ValueError(
                f"only {len(folds)} eligible outer folds remain for H{horizon}; require three"
            )
        for fold_number, (fold_name, outer_train, outer_valid) in enumerate(folds, 1):
            print(
                f"Preparing H{horizon} {fold_name}: train={len(outer_train)}, validation={len(outer_valid)}",
                flush=True,
            )
            _assert_temporal_partition(outer_train, outer_valid, horizon, boundary)
            # Preserve one common validation timestamp set across every ablation.
            usable_rows = x.iloc[outer_valid].notna().any(axis=1).to_numpy()
            eval_rows = outer_valid[usable_rows]
            if len(eval_rows) < 30:
                raise ValueError(
                    f"insufficient common validation coverage for {fold_name} H{horizon}"
                )
            zero_pred = np.zeros(len(eval_rows), float)
            mean_pred = np.full(len(eval_rows), float(np.mean(target[outer_train])))
            inner_folds = _inner_folds(outer_train, horizon)
            split_records.append(
                {
                    "horizon": horizon,
                    "fold": fold_name,
                    "outer_train_indices": outer_train.tolist(),
                    "outer_validation_indices": eval_rows.tolist(),
                    "validation_indices_excluded_by_common_coverage": outer_valid[
                        ~usable_rows
                    ].tolist(),
                    "inner_folds": [
                        {
                            "name": name,
                            "fit_indices": fit.tolist(),
                            "validation_indices": valid.tolist(),
                        }
                        for name, fit, valid in inner_folds
                    ],
                    "target_end_max_index": int(eval_rows.max() + horizon),
                    "target_boundary": boundary,
                    "horizon_purging_verified": True,
                }
            )
            (
                stable_features,
                reps,
                inner_imp,
                inner_clusters,
                inner_rep_audit,
                selection,
            ) = _inner_selection(
                x,
                target,
                outer_train,
                feature_sets,
                list(x.columns),
                horizon,
                boundary,
                seed=SEED + 1000 * horizon + fold_number,
            )
            selected_policy, policy_scores = _select_missingness_policy(
                x,
                target,
                inner_folds,
                list(x.columns),
            )
            selection["missingness_policy_selected_inner_only"] = selected_policy
            selection["missingness_policy_inner_scores"] = policy_scores.to_dict(
                "records"
            )
            if len(policy_scores):
                policy_scores = policy_scores.assign(
                    horizon=horizon, outer_fold=fold_name
                )
                inner_policy_rows.append(policy_scores)
            selection_by_fold[(horizon, fold_name)] = (stable_features, reps, selection)
            if len(inner_imp):
                inner_imp = inner_imp.assign(horizon=horizon, outer_fold=fold_name)
                inner_importance_rows.append(inner_imp)
            if len(inner_clusters):
                inner_clusters = inner_clusters.assign(
                    horizon=horizon, outer_fold=fold_name
                )
                inner_cluster_rows.append(inner_clusters)
            if len(inner_rep_audit):
                inner_rep_audit = inner_rep_audit.assign(
                    horizon=horizon, outer_fold=fold_name
                )
                representative_candidate_rows.append(inner_rep_audit)
            for feature in list(x.columns):
                selection_rows.append(
                    {
                        "horizon": horizon,
                        "outer_fold": fold_name,
                        "original_timeline_index": int(outer_valid[0]),
                        "validation_start_index": int(eval_rows.min()),
                        "validation_end_index": int(eval_rows.max()),
                        "feature": feature,
                        "selected_stable": feature in stable_features,
                        "selected_cluster_representative": feature in reps,
                        "selection_status": selection.get(
                            "status", "INSUFFICIENT_EVIDENCE"
                        ),
                        "selection_inner_folds": selection.get("inner_fold_count", 0),
                        "selection_frozen_before_outer_prediction": True,
                        "target_boundary": boundary,
                        "target_end_max_index": int(eval_rows.max() + horizon),
                        "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                        "configuration_id": f"nested_v1_h{horizon}_{fold_name}",
                    }
                )
                stable_frequency.append(
                    {
                        "horizon": horizon,
                        "outer_fold": fold_name,
                        "feature": feature,
                        "selected": feature in stable_features,
                    }
                )
                representative_frequency.append(
                    {
                        "horizon": horizon,
                        "outer_fold": fold_name,
                        "feature": feature,
                        "selected": feature in reps,
                    }
                )
            for name, member_list in groups.items():
                selected_cols = [col for col in member_list if col in x.columns]
                group_coverage_rows.append(
                    {
                        "horizon": horizon,
                        "fold": fold_name,
                        "feature_group": name,
                        "training_rows": len(outer_train),
                        "feature_count": len(selected_cols),
                        "missing_fraction_training": float(
                            x.loc[outer_train, selected_cols].isna().mean().mean()
                        )
                        if selected_cols
                        else np.nan,
                        "evaluation_rows_common": len(eval_rows),
                        "evaluation_missing_fraction": float(
                            x.loc[eval_rows, selected_cols].isna().mean().mean()
                        )
                        if selected_cols
                        else np.nan,
                    }
                )
            for feature in x.columns:
                feature_coverage_rows.append(
                    {
                        "horizon": horizon,
                        "fold": fold_name,
                        "feature": feature,
                        "training_rows": len(outer_train),
                        "valid_training_observations": int(
                            x.loc[outer_train, feature].notna().sum()
                        ),
                        "training_missingness_rate": float(
                            x.loc[outer_train, feature].isna().mean()
                        ),
                        "valid_evaluation_observations": int(
                            x.loc[eval_rows, feature].notna().sum()
                        ),
                        "evaluation_missingness_rate": float(
                            x.loc[eval_rows, feature].isna().mean()
                        ),
                        "feature_group": _group_for_features(list(x.columns)).get(
                            feature, "unknown"
                        ),
                    }
                )

            cluster_frame, cluster_pairs = _correlation_clusters(
                x.loc[outer_train, list(x.columns)], groups
            )
            cluster_frame = cluster_frame.assign(
                horizon=horizon,
                fold=fold_name,
                training_start_index=int(outer_train.min()),
                training_end_index=int(outer_train.max()),
            )
            membership_rows.append(cluster_frame)
            if len(cluster_pairs):
                cluster_pairs = cluster_pairs.assign(
                    horizon=horizon,
                    fold=fold_name,
                    training_start_index=int(outer_train.min()),
                    training_end_index=int(outer_train.max()),
                )
                cluster_pair_rows.append(cluster_pairs)
            for threshold in (0.85, 0.90, 0.95):
                threshold_clusters, _ = _correlation_clusters(
                    x.loc[outer_train, list(x.columns)],
                    groups,
                    threshold=threshold,
                )
                counts = threshold_clusters.groupby("cluster_id").feature.size()
                threshold_rows.append(
                    {
                        "horizon": horizon,
                        "fold": fold_name,
                        "threshold": threshold,
                        "cluster_count": int(counts.size),
                        "multi_feature_cluster_count": int((counts > 1).sum()),
                        "largest_cluster_size": int(counts.max()),
                        "training_rows": len(outer_train),
                    }
                )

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
                    prediction_rows.append(
                        {
                            "model": "ridge",
                            "feature_set": feature_set,
                            "horizon": horizon,
                            "fold": fold_name,
                            "original_timeline_index": int(row_index),
                            "target_end_index": int(row_index + horizon),
                            "observation_date": dates.iloc[row_index].strftime(
                                "%Y-%m-%d"
                            ),
                            "actual_return": float(actual[local]),
                            "predicted_return": float(pred[local]),
                            "feature_count": len(state["feature_order"]),
                            "training_rows": len(outer_train),
                            "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                            "configuration_id": f"nested_v1_h{horizon}_{fold_name}_{feature_set}",
                        }
                    )
                zero = np.zeros(len(actual), float)
                forecast_rows.append(
                    _metric_row(
                        actual,
                        pred,
                        zero,
                        model="ridge",
                        feature_set=feature_set,
                        horizon=horizon,
                        fold=fold_name,
                        train_count=len(outer_train),
                        feature_count=len(state["feature_order"]),
                    )
                )

            # Compare complete-case and train-fitted imputation on exactly the
            # same all-feature-complete validation timestamps.
            complete_eval_mask = (
                x.loc[eval_rows, list(x.columns)].notna().all(axis=1).to_numpy()
            )
            complete_eval_rows = eval_rows[complete_eval_mask]
            complete_train_mask = (
                x.loc[outer_train, list(x.columns)].notna().all(axis=1).to_numpy()
            )
            complete_train_rows = outer_train[complete_train_mask]
            complete_prediction = np.array([], dtype=float)
            if len(complete_train_rows) >= 50 and len(complete_eval_rows) >= 20:
                complete_prediction, complete_state = _fit_ridge(
                    x.loc[complete_train_rows, list(x.columns)],
                    target[complete_train_rows],
                    x.loc[complete_eval_rows, list(x.columns)],
                )
                imputed_common = _predict_ridge(
                    ridge_states["all_features"],
                    x.loc[complete_eval_rows, list(x.columns)],
                )
                for policy, pred in (
                    ("complete_case", complete_prediction),
                    ("train_only_median_imputation", imputed_common),
                ):
                    missingness_rows.append(
                        {
                            "horizon": horizon,
                            "fold": fold_name,
                            "policy": policy,
                            "comparison_window": "paired_complete_case_timestamps",
                            "training_rows": len(complete_train_rows)
                            if policy == "complete_case"
                            else len(outer_train),
                            "evaluation_rows": len(complete_eval_rows),
                            "evaluation_retention_fraction": len(complete_eval_rows)
                            / len(eval_rows),
                            "evaluation_start_index": int(complete_eval_rows.min()),
                            "evaluation_end_index": int(complete_eval_rows.max()),
                            **_metric_record(target[complete_eval_rows], pred),
                        }
                    )
                cc_pred_by_row = dict(
                    zip(complete_eval_rows.tolist(), complete_prediction.tolist())
                )
            else:
                cc_pred_by_row = {}
            for policy, rows_for_eval, pred in (
                (
                    "train_only_median_imputation",
                    eval_rows,
                    ridge_predictions["all_features"],
                ),
            ):
                missingness_rows.append(
                    {
                        "horizon": horizon,
                        "fold": fold_name,
                        "policy": policy,
                        "comparison_window": "all_common_validation_timestamps",
                        "training_rows": len(outer_train),
                        "evaluation_rows": len(rows_for_eval),
                        "evaluation_retention_fraction": len(rows_for_eval)
                        / len(outer_valid),
                        "evaluation_start_index": int(rows_for_eval.min()),
                        "evaluation_end_index": int(rows_for_eval.max()),
                        **_metric_record(target[rows_for_eval], pred),
                    }
                )
            if selected_policy == "complete_case" and cc_pred_by_row:
                selected_eval_rows = complete_eval_rows
                selected_pred = np.asarray(
                    [cc_pred_by_row[index] for index in selected_eval_rows], float
                )
            else:
                selected_eval_rows, selected_pred = (
                    eval_rows,
                    ridge_predictions["all_features"],
                )
            missingness_rows.append(
                {
                    "horizon": horizon,
                    "fold": fold_name,
                    "policy": f"inner_selected:{selected_policy}",
                    "comparison_window": "outer_validation_frozen_by_inner_selection",
                    "training_rows": len(complete_train_rows)
                    if selected_policy == "complete_case"
                    else len(outer_train),
                    "evaluation_rows": len(selected_eval_rows),
                    "evaluation_retention_fraction": len(selected_eval_rows)
                    / len(outer_valid),
                    "evaluation_start_index": int(selected_eval_rows.min()),
                    "evaluation_end_index": int(selected_eval_rows.max()),
                    **_metric_record(target[selected_eval_rows], selected_pred),
                }
            )

            # Fit each AutoGluon feature ablation with an inner chronological
            # tuning tail wholly inside outer training.
            ag_predictions: dict[str, np.ndarray] = {}
            ag_predictors: dict[str, Any] = {}
            if include_autogluon:
                fit_rows, tune_rows = _autogluon_tuning_partition(
                    outer_train, horizon, boundary
                )
                if len(fit_rows) < 50 or len(tune_rows) < 20:
                    model_configs[f"autogluon:H{horizon}:{fold_name}"] = {
                        "status": "INSUFFICIENT_INNER_TUNING_ROWS"
                    }
                else:
                    if np.any(tune_rows + horizon >= eval_rows.min()):
                        raise ValueError(
                            "AutoGluon tuning target overlaps outer validation"
                        )
                    for feature_set, columns in specs.items():
                        if not columns:
                            model_configs[
                                f"autogluon:{feature_set}:H{horizon}:{fold_name}"
                            ] = {"status": "INSUFFICIENT_FEATURE_SET"}
                            continue
                        model_path = (
                            run_dir
                            / "models"
                            / f"autogluon_h{horizon}_{fold_name}_{feature_set}"
                        )
                        try:
                            ag_pred, predictor, ag_columns = _fit_autogluon(
                                x.loc[fit_rows, columns],
                                target[fit_rows],
                                x.loc[tune_rows, columns],
                                target[tune_rows],
                                x.loc[eval_rows, columns],
                                model_path,
                                ag_time_limit,
                            )
                            model_counts["autogluon_fits"] += 1
                            ag_predictions[feature_set] = ag_pred
                            model_configs[
                                f"autogluon:{feature_set}:H{horizon}:{fold_name}"
                            ] = {
                                "status": "FIT",
                                "model_path": str(model_path.relative_to(run_dir)),
                                "best_model": predictor.model_best,
                                "fit_rows": len(fit_rows),
                                "tuning_rows": len(tune_rows),
                                "evaluation_rows": len(eval_rows),
                                "feature_count_input": len(columns),
                                "feature_count_with_train_data": len(ag_columns),
                                "feature_columns": ag_columns,
                                "tuning_start_index": int(tune_rows.min()),
                                "tuning_end_index": int(tune_rows.max()),
                                "target_end_before_validation": bool(
                                    np.all(tune_rows + horizon < eval_rows.min())
                                ),
                                "native_missing_value_handling": True,
                                "time_limit_seconds": ag_time_limit,
                            }
                            if feature_set == "all_features":
                                ag_predictors[feature_set] = predictor
                            for local, row_index in enumerate(eval_rows):
                                prediction_rows.append(
                                    {
                                        "model": "autogluon",
                                        "feature_set": feature_set,
                                        "horizon": horizon,
                                        "fold": fold_name,
                                        "original_timeline_index": int(row_index),
                                        "target_end_index": int(row_index + horizon),
                                        "observation_date": dates.iloc[
                                            row_index
                                        ].strftime("%Y-%m-%d"),
                                        "actual_return": float(target[row_index]),
                                        "predicted_return": float(ag_pred[local]),
                                        "feature_count": len(ag_columns),
                                        "training_rows": len(fit_rows),
                                        "dataset_fingerprint": _digest(
                                            dataset_dir / "X.csv"
                                        ),
                                        "configuration_id": f"nested_v1_h{horizon}_{fold_name}_{feature_set}",
                                    }
                                )
                            forecast_rows.append(
                                _metric_row(
                                    target[eval_rows],
                                    ag_pred,
                                    zero_pred,
                                    model="autogluon",
                                    feature_set=feature_set,
                                    horizon=horizon,
                                    fold=fold_name,
                                    train_count=len(fit_rows),
                                    feature_count=len(ag_columns),
                                )
                            )
                        except Exception as exc:
                            model_counts["autogluon_failures"] += 1
                            model_configs[
                                f"autogluon:{feature_set}:H{horizon}:{fold_name}"
                            ] = {
                                "status": "FAILED",
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "fit_rows": len(fit_rows),
                                "tuning_rows": len(tune_rows),
                                "evaluation_rows": len(eval_rows),
                                "target_end_before_validation": True,
                            }
                            print(
                                f"AutoGluon {feature_set} H{horizon} {fold_name} failed: {type(exc).__name__}: {exc}",
                                flush=True,
                            )
                # Native-missing AutoGluon full-model block importance.
                if "all_features" in ag_predictors:
                    predictor = ag_predictors["all_features"]
                    ag_feature_names = model_configs[
                        f"autogluon:all_features:H{horizon}:{fold_name}"
                    ]["feature_columns"]
                    ag_validation = x.loc[eval_rows, ag_feature_names]

                    def ag_predict(
                        frame: pd.DataFrame, p: Any = predictor
                    ) -> np.ndarray:
                        return _autogluon_inner_features(p, frame)

                    ag_individual, ag_grouped, ag_point_diffs = _permutation_importance(
                        "autogluon",
                        ag_predict,
                        ag_validation,
                        target[eval_rows],
                        ag_feature_names,
                        cluster_frame,
                        horizon=horizon,
                        fold=fold_name,
                        seed=SEED + 5_000_000 + horizon * 10_000 + fold_number,
                    )
                    feature_group = _group_for_features(list(x.columns))
                    for row in ag_individual:
                        row.update(
                            {
                                "feature_group": feature_group.get(
                                    row["feature"], "unknown"
                                ),
                                "availability_status": "ASSESSED",
                                "original_timeline_index": int(eval_rows.min()),
                                "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                "configuration_id": f"nested_v1_h{horizon}_{fold_name}_autogluon_all_features",
                            }
                        )
                    importances.extend(ag_individual)
                    for feature in set(x.columns) - set(ag_feature_names):
                        importances.append(
                            {
                                "feature": feature,
                                "feature_group": feature_group.get(feature, "unknown"),
                                "model": "autogluon",
                                "horizon": horizon,
                                "fold": fold_name,
                                "baseline_rmse": _rmse(
                                    target[eval_rows], ag_predict(ag_validation)
                                ),
                                "permuted_rmse": np.nan,
                                "delta_rmse": np.nan,
                                "importance_std": np.nan,
                                "importance_mean": np.nan,
                                "importance_uncertainty": np.nan,
                                "positive_importance": False,
                                "importance_rank": np.nan,
                                "permutation_repeats": 0,
                                "permutation_method": "not evaluated: no finite fit-block observations",
                                "availability_status": "BLOCKED_BY_AVAILABILITY",
                                "original_timeline_index": int(eval_rows.min()),
                                "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                "configuration_id": f"nested_v1_h{horizon}_{fold_name}_autogluon_all_features",
                            }
                        )
                    for row in ag_grouped:
                        row.update(
                            {
                                "original_timeline_index": int(eval_rows.min()),
                                "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                "configuration_id": f"nested_v1_h{horizon}_{fold_name}_autogluon_all_features",
                            }
                        )
                    cluster_importances.extend(ag_grouped)
                    for name, losses in ag_point_diffs.items():
                        for local, row_index in enumerate(eval_rows):
                            point_loss_rows.append(
                                {
                                    "model": "autogluon",
                                    "horizon": horizon,
                                    "fold": fold_name,
                                    "importance_key": name,
                                    "original_timeline_index": int(row_index),
                                    "paired_squared_error_delta": float(losses[local]),
                                }
                            )

                if "all_features" in ag_predictions:
                    native_pred = ag_predictions["all_features"]
                    missingness_rows.append(
                        {
                            "horizon": horizon,
                            "fold": fold_name,
                            "policy": "autogluon_native_missing",
                            "comparison_window": "all_common_validation_timestamps",
                            "training_rows": len(fit_rows),
                            "evaluation_rows": len(eval_rows),
                            "evaluation_retention_fraction": len(eval_rows)
                            / len(outer_valid),
                            "evaluation_start_index": int(eval_rows.min()),
                            "evaluation_end_index": int(eval_rows.max()),
                            **_metric_record(target[eval_rows], native_pred),
                        }
                    )
                    if len(complete_eval_rows) and len(complete_eval_rows) >= 20:
                        common_native = np.asarray(
                            [
                                native_pred[np.where(eval_rows == idx)[0][0]]
                                for idx in complete_eval_rows
                            ]
                        )
                        missingness_rows.append(
                            {
                                "horizon": horizon,
                                "fold": fold_name,
                                "policy": "autogluon_native_missing",
                                "comparison_window": "paired_complete_case_timestamps",
                                "training_rows": len(fit_rows),
                                "evaluation_rows": len(complete_eval_rows),
                                "evaluation_retention_fraction": len(complete_eval_rows)
                                / len(eval_rows),
                                "evaluation_start_index": int(complete_eval_rows.min()),
                                "evaluation_end_index": int(complete_eval_rows.max()),
                                **_metric_record(
                                    target[complete_eval_rows], common_native
                                ),
                            }
                        )

            if complete_train_rows.size:
                missingness_rows.append(
                    {
                        "horizon": horizon,
                        "fold": fold_name,
                        "policy": "complete_case",
                        "comparison_window": "training_coverage",
                        "training_rows": len(complete_train_rows),
                        "evaluation_rows": len(complete_eval_rows),
                        "evaluation_retention_fraction": len(complete_eval_rows)
                        / len(eval_rows)
                        if len(eval_rows)
                        else 0,
                        "evaluation_start_index": int(complete_eval_rows.min())
                        if len(complete_eval_rows)
                        else None,
                        "evaluation_end_index": int(complete_eval_rows.max())
                        if len(complete_eval_rows)
                        else None,
                        "earliest_complete_case_index": int(
                            np.flatnonzero(x.notna().all(axis=1).to_numpy())[0]
                        )
                        if x.notna().all(axis=1).any()
                        else None,
                    }
                )

            for baseline_name, baseline_pred in (
                ("zero_return", zero_pred),
                ("historical_mean_return", mean_pred),
            ):
                for local, row_index in enumerate(eval_rows):
                    prediction_rows.append(
                        {
                            "model": baseline_name,
                            "feature_set": "all_features",
                            "horizon": horizon,
                            "fold": fold_name,
                            "original_timeline_index": int(row_index),
                            "target_end_index": int(row_index + horizon),
                            "observation_date": dates.iloc[row_index].strftime(
                                "%Y-%m-%d"
                            ),
                            "actual_return": float(target[row_index]),
                            "predicted_return": float(baseline_pred[local]),
                            "feature_count": 0,
                            "training_rows": len(outer_train),
                            "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                            "configuration_id": f"nested_v1_h{horizon}_{fold_name}_{baseline_name}",
                        }
                    )
                forecast_rows.append(
                    _metric_row(
                        target[eval_rows],
                        baseline_pred,
                        zero_pred,
                        model=baseline_name,
                        feature_set="all_features",
                        horizon=horizon,
                        fold=fold_name,
                        train_count=len(outer_train),
                        feature_count=0,
                    )
                )

            # Individual and joint cluster permutation importance on outer validation.
            ridge_all_state = ridge_states.get("all_features")
            if ridge_all_state:
                ridge_eval = x.loc[eval_rows, ridge_all_state["feature_order"]]

                def ridge_predict(
                    frame: pd.DataFrame, state: dict[str, Any] = ridge_all_state
                ) -> np.ndarray:
                    return _predict_ridge(state, frame)

                individual, grouped, point_diffs = _permutation_importance(
                    "ridge",
                    ridge_predict,
                    ridge_eval,
                    target[eval_rows],
                    ridge_all_state["feature_order"],
                    cluster_frame,
                    horizon=horizon,
                    fold=fold_name,
                    seed=SEED + horizon * 10_000 + fold_number,
                )
                feature_group = _group_for_features(list(x.columns))
                for row in individual:
                    row.update(
                        {
                            "feature_group": feature_group.get(
                                row["feature"], "unknown"
                            ),
                            "availability_status": "ASSESSED",
                            "original_timeline_index": int(eval_rows.min()),
                            "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                            "configuration_id": f"nested_v1_h{horizon}_{fold_name}_ridge_all_features",
                        }
                    )
                importances.extend(individual)
                for feature in set(x.columns) - set(ridge_all_state["feature_order"]):
                    importances.append(
                        {
                            "feature": feature,
                            "feature_group": feature_group.get(feature, "unknown"),
                            "model": "ridge",
                            "horizon": horizon,
                            "fold": fold_name,
                            "baseline_rmse": _rmse(
                                target[eval_rows], ridge_predict(ridge_eval)
                            ),
                            "permuted_rmse": np.nan,
                            "delta_rmse": np.nan,
                            "importance_std": np.nan,
                            "importance_mean": np.nan,
                            "importance_uncertainty": np.nan,
                            "positive_importance": False,
                            "importance_rank": np.nan,
                            "permutation_repeats": 0,
                            "permutation_method": "not evaluated: no finite training observations",
                            "availability_status": "BLOCKED_BY_AVAILABILITY",
                            "original_timeline_index": int(eval_rows.min()),
                            "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                            "configuration_id": f"nested_v1_h{horizon}_{fold_name}_ridge_all_features",
                        }
                    )
                for row in grouped:
                    row.update(
                        {
                            "original_timeline_index": int(eval_rows.min()),
                            "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                            "configuration_id": f"nested_v1_h{horizon}_{fold_name}_ridge_all_features",
                        }
                    )
                cluster_importances.extend(grouped)
                for name, losses in point_diffs.items():
                    for local, row_index in enumerate(eval_rows):
                        point_loss_rows.append(
                            {
                                "model": "ridge",
                                "horizon": horizon,
                                "fold": fold_name,
                                "importance_key": name,
                                "original_timeline_index": int(row_index),
                                "paired_squared_error_delta": float(losses[local]),
                            }
                        )

    # Freeze empirical outputs only after every eligible outer fold is complete.
    predictions = pd.DataFrame(prediction_rows)
    metric_frame = pd.DataFrame(forecast_rows)
    importance_frame = pd.DataFrame(importances)
    cluster_importance_frame = pd.DataFrame(cluster_importances)
    point_loss_frame = pd.DataFrame(point_loss_rows)
    importance_frame, cluster_importance_frame = _attach_importance_uncertainty(
        importance_frame,
        cluster_importance_frame,
        point_loss_frame,
        predictions,
    )
    metric_frame = metric_frame.merge(
        _paired_error_evidence(predictions),
        on=["horizon", "model", "feature_set", "fold"],
        how="left",
        validate="one_to_one",
    )
    paired_subsets = _paired_subset_comparison(predictions)
    paired_oof = _paired_oof_comparison(predictions)
    if not paired_subsets.empty:
        metric_frame = metric_frame.merge(
            paired_subsets[
                [
                    "horizon",
                    "model",
                    "feature_set",
                    "fold",
                    "paired_mse_improvement_vs_full",
                    "paired_mse_ci_95_low",
                    "paired_mse_ci_95_high",
                    "p_value_unadjusted",
                    "p_value_holm",
                ]
            ],
            on=["horizon", "model", "feature_set", "fold"],
            how="left",
        )
    if not metric_frame.empty:
        metric_frame["same_validation_timestamps_within_fold"] = (
            metric_frame.groupby(["horizon", "fold"]).n.transform("nunique").eq(1)
        )
    importance_stability = _feature_importance_stability(importance_frame)
    if not importance_stability.empty:
        for horizon, indexes in importance_stability.groupby("horizon").groups.items():
            p = []
            for idx in indexes:
                feature = importance_stability.loc[idx, "feature"]
                subset = (
                    point_loss_frame.loc[
                        (point_loss_frame.model.eq("ridge"))
                        & point_loss_frame.horizon.eq(horizon)
                        & point_loss_frame.importance_key.eq(feature)
                    ]
                    .sort_values(["fold", "original_timeline_index"])
                    .paired_squared_error_delta.to_numpy(float)
                )
                if len(subset) < 30:
                    p.append(1.0)
                    continue
                test = block_bootstrap_mean_test(
                    subset,
                    replicates=BOOTSTRAP_REPLICATES,
                    seed=SEED + int(horizon) * 1103 + idx,
                )
                p.append(float(test.get("p_value_unadjusted", 1.0)))
            q = holm_adjust(p)
            importance_stability.loc[indexes, "p_value_unadjusted"] = p
            importance_stability.loc[indexes, "p_value_holm"] = q
        # A positive loss increase in two folds is only a candidate; corrected
        # uncertainty is required for the strongest decision class.
        cluster_summary = (
            cluster_importance_frame.loc[cluster_importance_frame.model.eq("ridge")]
            .groupby(
                ["horizon", "members"],
                as_index=False,
            )
            .agg(
                mean_delta_rmse=("delta_rmse", "mean"),
                positive_fold_count=("positive_importance", "sum"),
                folds_assessed=("fold", "nunique"),
                importance_std=("delta_rmse", "std"),
            )
            if len(cluster_importance_frame)
            else pd.DataFrame()
        )
        stable_cluster_members = set()
        if len(cluster_summary):
            stable_cluster_members = set(
                cluster_summary.loc[
                    cluster_summary.positive_fold_count.ge(2)
                    & cluster_summary.mean_delta_rmse.gt(0),
                    "members",
                ]
            )
        decisions = []
        for row in importance_stability.itertuples():
            positive = row.positive_importance_frequency
            members = next(
                (m for m in stable_cluster_members if row.feature in m.split("|")), None
            )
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
        importance_stability["important_correlated_cluster_with_weak_individual"] = (
            False
        )
        for index, decision, cluster_evidence in decisions:
            importance_stability.loc[index, "research_decision"] = decision
            importance_stability.loc[
                index, "important_correlated_cluster_with_weak_individual"
            ] = cluster_evidence

    if len(cluster_importance_frame):
        cluster_summary = (
            cluster_importance_frame.loc[cluster_importance_frame.model.eq("ridge")]
            .groupby(
                ["horizon", "members"],
                as_index=False,
            )
            .agg(
                mean_delta_rmse=("delta_rmse", "mean"),
                median_delta_rmse=("delta_rmse", "median"),
                importance_std=("delta_rmse", "std"),
                positive_fold_count=("positive_importance", "sum"),
                folds_assessed=("fold", "nunique"),
                cluster_size=("cluster_size", "max"),
                p_value_holm=("p_value_holm", "min"),
            )
        )
        cluster_summary["research_decision"] = np.select(
            [
                cluster_summary.positive_fold_count.ge(2)
                & cluster_summary.mean_delta_rmse.gt(0)
                & cluster_summary.p_value_holm.lt(0.05),
                cluster_summary.positive_fold_count.ge(2)
                & cluster_summary.mean_delta_rmse.gt(0),
            ],
            ["STABLE_INCREMENTAL_VALUE", "POTENTIALLY_USEFUL"],
            default="REDUNDANT_OR_UNSTABLE",
        )
        cluster_importance_frame = cluster_importance_frame.merge(
            cluster_summary[["horizon", "members", "research_decision"]],
            on=["horizon", "members"],
            how="left",
        )
    else:
        cluster_summary = pd.DataFrame()

    aggregate_metrics = (
        metric_frame.groupby(["horizon", "model", "feature_set"], as_index=False).agg(
            folds_assessed=("fold", "nunique"),
            total_validation_rows=("n", "sum"),
            mean_rmse=("return_rmse", "mean"),
            median_rmse=("return_rmse", "median"),
            rmse_std_across_folds=("return_rmse", "std"),
            mean_mae=("return_mae", "mean"),
            mean_forecast_correlation=("forecast_correlation", "mean"),
            mean_directional_accuracy=("directional_accuracy", "mean"),
            mean_always_positive_accuracy=(
                "always_positive_directional_accuracy",
                "mean",
            ),
            mean_rmse_improvement_vs_zero=("rmse_improvement_vs_zero", "mean"),
            mean_dispersion_ratio=("forecast_to_actual_dispersion_ratio", "mean"),
        )
        if len(metric_frame)
        else pd.DataFrame()
    )

    # The global decision evaluates the predeclared nested selection procedure;
    # outer results are never fed back into any model or feature selection.
    selected_summary = (
        aggregate_metrics.loc[
            aggregate_metrics.model.eq("ridge")
            & aggregate_metrics.feature_set.eq("stable_features")
        ].set_index("horizon")
        if len(aggregate_metrics)
        else pd.DataFrame()
    )
    full_summary = (
        aggregate_metrics.loc[
            aggregate_metrics.model.eq("ridge")
            & aggregate_metrics.feature_set.eq("all_features")
        ].set_index("horizon")
        if len(aggregate_metrics)
        else pd.DataFrame()
    )
    improved_horizons = 0
    if not selected_summary.empty and not full_summary.empty:
        for h in selected_summary.index.intersection(full_summary.index):
            paired = metric_frame.loc[
                (metric_frame.horizon.eq(h))
                & metric_frame.model.eq("ridge")
                & metric_frame.feature_set.eq("stable_features")
            ].merge(
                metric_frame.loc[
                    (metric_frame.horizon.eq(h))
                    & metric_frame.model.eq("ridge")
                    & metric_frame.feature_set.eq("all_features")
                ],
                on=["horizon", "fold"],
                suffixes=("_selected", "_full"),
            )
            evidence = paired_oof.loc[
                (paired_oof.horizon.eq(h))
                & paired_oof.model.eq("ridge")
                & paired_oof.feature_set.eq("stable_features")
            ]
            selected_fold_rows = metric_frame.loc[
                (metric_frame.horizon.eq(h))
                & metric_frame.model.eq("ridge")
                & metric_frame.feature_set.eq("stable_features")
            ]
            if (
                len(paired) == 3
                and (paired.return_rmse_selected < paired.return_rmse_full).sum() >= 2
                and selected_fold_rows.rmse_improvement_vs_zero.gt(0).sum() >= 2
                and len(evidence) == 1
                and evidence.iloc[0].paired_mse_ci_95_low > 0
            ):
                improved_horizons += 1
    global_decision = (
        "FEATURE_SUBSET_IMPROVES_FORECASTING"
        if improved_horizons >= 2
        else "MIXED_OR_INCONCLUSIVE"
        if improved_horizons == 1
        else "NO_DEMONSTRATED_IMPROVEMENT"
        if all(len(_outer_folds(split, h, boundary)) == 3 for h in HORIZONS)
        and model_counts["ridge_fits"]
        else "BLOCKED_BY_VALIDATION"
    )

    predictions.to_csv(
        run_dir / "outer_predictions.csv", index=False, float_format="%.17g"
    )
    importance_frame.to_csv(
        run_dir / "feature_importance_by_fold.csv", index=False, float_format="%.17g"
    )
    cluster_importance_frame.to_csv(
        run_dir / "cluster_importance_by_fold.csv", index=False, float_format="%.17g"
    )
    importance_stability.to_csv(
        run_dir / "feature_importance_stability.csv", index=False, float_format="%.17g"
    )
    membership_frame = pd.concat(membership_rows, ignore_index=True)
    (
        pd.concat(cluster_pair_rows, ignore_index=True)
        if cluster_pair_rows
        else pd.DataFrame()
    ).to_csv(
        run_dir / "cluster_pairwise_support.csv",
        index=False,
    )
    metric_frame.to_csv(
        run_dir / "forecast_metrics_by_fold.csv", index=False, float_format="%.17g"
    )
    paired_summary = (
        paired_subsets.groupby(["horizon", "model", "feature_set"], as_index=False).agg(
            paired_folds=("fold", "nunique"),
            mean_paired_mse_improvement_vs_full=(
                "paired_mse_improvement_vs_full",
                "mean",
            ),
            folds_better_than_full=(
                "paired_mse_improvement_vs_full",
                lambda values: int((values > 0).sum()),
            ),
            minimum_holm_p_value=("p_value_holm", "min"),
        )
        if len(paired_subsets)
        else pd.DataFrame()
    )
    subset_comparison = aggregate_metrics.merge(
        paired_summary, on=["horizon", "model", "feature_set"], how="left"
    )
    if len(paired_oof):
        subset_comparison = subset_comparison.merge(
            paired_oof[
                [
                    "horizon",
                    "model",
                    "feature_set",
                    "paired_oof_rows",
                    "paired_mse_improvement_vs_full",
                    "paired_mse_ci_95_low",
                    "paired_mse_ci_95_high",
                    "p_value_unadjusted",
                    "p_value_holm",
                ]
            ],
            on=["horizon", "model", "feature_set"],
            how="left",
        )
    subset_comparison.to_csv(
        run_dir / "feature_subset_oof_comparison.csv", index=False, float_format="%.17g"
    )
    aggregate_metrics.to_csv(
        run_dir / "feature_group_ablation.csv", index=False, float_format="%.17g"
    )
    (
        pd.concat(inner_policy_rows, ignore_index=True)
        if inner_policy_rows
        else pd.DataFrame()
    ).to_csv(
        run_dir / "missingness_policy_inner_selection.csv",
        index=False,
    )
    pd.DataFrame(missingness_rows).to_csv(
        run_dir / "missingness_policy_comparison.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(group_coverage_rows).to_csv(
        run_dir / "missingness_group_coverage.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(selection_rows).to_csv(
        run_dir / "feature_selection_audit.csv", index=False
    )
    stable_frequency_frame = (
        pd.DataFrame(stable_frequency)
        .groupby(["horizon", "feature"], as_index=False)
        .agg(
            selection_count=("selected", "sum"),
            selection_frequency=("selected", "mean"),
            folds_assessed=("selected", "count"),
        )
    )
    representative_frequency_frame = (
        pd.DataFrame(representative_frequency)
        .groupby(["horizon", "feature"], as_index=False)
        .agg(
            representative_count=("selected", "sum"),
            representative_frequency=("selected", "mean"),
            folds_assessed=("selected", "count"),
        )
    )
    stable_frequency_frame.to_csv(
        run_dir / "stable_feature_selection_frequency.csv",
        index=False,
        float_format="%.17g",
    )
    representative_frequency_frame.to_csv(
        run_dir / "feature_selection_frequency.csv", index=False, float_format="%.17g"
    )
    (
        pd.concat(inner_importance_rows, ignore_index=True)
        if inner_importance_rows
        else pd.DataFrame()
    ).to_csv(
        run_dir / "inner_feature_importance_by_fold.csv",
        index=False,
        float_format="%.17g",
    )
    (
        pd.concat(inner_cluster_rows, ignore_index=True)
        if inner_cluster_rows
        else pd.DataFrame()
    ).to_csv(
        run_dir / "inner_cluster_membership.csv",
        index=False,
    )
    (
        pd.concat(representative_candidate_rows, ignore_index=True)
        if representative_candidate_rows
        else pd.DataFrame()
    ).to_csv(
        run_dir / "feature_representative_candidates.csv",
        index=False,
    )
    pd.DataFrame(feature_coverage_rows).to_csv(
        run_dir / "feature_missingness_by_fold.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(threshold_rows).to_csv(
        run_dir / "cluster_threshold_sensitivity.csv", index=False
    )
    cluster_summary.to_csv(
        run_dir / "cluster_importance_stability.csv", index=False, float_format="%.17g"
    )
    paired_subsets.to_csv(
        run_dir / "paired_subset_comparisons.csv", index=False, float_format="%.17g"
    )
    _cluster_fold_stability(membership_frame).to_csv(
        run_dir / "cluster_stability_across_folds.csv",
        index=False,
        float_format="%.17g",
    )
    prediction_correlation_frame = _prediction_correlation(predictions)
    prediction_correlation_frame.to_csv(
        run_dir / "forecast_correlation_by_feature_set.csv",
        index=False,
        float_format="%.17g",
    )
    final_training_rows = np.asarray(
        split["final_development_split"]["train_row_indices"], dtype=int
    )
    distribution_shift = _missingness_distribution_shift(x, final_training_rows, groups)
    distribution_shift.to_csv(
        run_dir / "missingness_distribution_shift.csv",
        index=False,
        float_format="%.17g",
    )
    membership_frame.to_csv(run_dir / "feature_cluster_membership.csv", index=False)
    figure_files = _write_figures(
        run_dir,
        importance_frame,
        cluster_summary,
        aggregate_metrics,
        aggregate_metrics,
        pd.DataFrame(missingness_rows),
        importance_stability,
        stable_frequency_frame,
        membership_frame,
        split_records,
    )
    (run_dir / "nested_split_manifest.json").write_text(
        json.dumps(
            {
                "canonical_timeline_boundary": boundary,
                "strict_rule": "origin_index + horizon < boundary",
                "horizons": list(HORIZONS),
                "folds": split_records,
                "holdout_rows_loaded_for_modeling": 0,
                "target_construction": "log(close[t+h] / close[t]) from original timeline close values",
                "preprocessing": "Ridge median and standardization fitted on each model's training rows; AutoGluon native missing-value support",
                "cluster_estimator": "training-only Pearson; average linkage on 1-abs(r); cut at 0.10",
                "cluster_undefined_policy": "pair estimates require at least 30 training pairs; undefined edges get max dissimilarity and therefore cannot create a >=0.90 correlated cluster",
                "feature_selection": "inner-fold block-permutation importance; candidate sizes selected by one-standard-error rule; then frozen before outer prediction",
                "models": model_configs,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    complete_train_count, first_complete_train = _write_research_report(
        run_dir,
        x=x,
        boundary=boundary,
        final_training_rows=final_training_rows,
        dates=dates,
        aggregate_metrics=aggregate_metrics,
        importance_stability=importance_stability,
        inner_policy_rows=inner_policy_rows,
        missingness_rows=missingness_rows,
        model_configs=model_configs,
        global_decision=global_decision,
        ag_time_limit=ag_time_limit,
        horizons=HORIZONS,
        seed=SEED,
        permutation_repeats=PERMUTATION_REPEATS,
        block_length=BLOCK_LENGTH,
        bootstrap_replicates=BOOTSTRAP_REPLICATES,
    )
    code_path = Path(__file__).resolve()
    correlation_helpers_path = code_path.parent / "selection" / "correlation.py"
    evidence_helpers_path = code_path.parent / "selection" / "evidence.py"
    report_helpers_path = code_path.parent / "reporting" / "feature_importance.py"
    permutation_helpers_path = code_path.parent / "selection" / "permutation.py"
    nested_helpers_path = code_path.parent / "selection" / "nested.py"
    data_helpers_path = code_path.parent / "selection" / "data.py"
    ranking_helpers_path = code_path.parent / "selection" / "ranking.py"
    repo = code_path.parents[3]
    try:
        git_version = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
    except (subprocess.CalledProcessError, OSError):
        git_version = "unavailable"
    development_fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(x, index=False).values.tobytes()
    ).hexdigest()
    input_paths = [
        dataset_dir / "X.csv",
        dataset_dir / "metadata.csv",
        dataset_dir / "contract.json",
        split_path,
        correlation_dir / "correlation_matrix.csv",
        correlation_dir / "feature_clusters.csv",
        code_path,
        correlation_helpers_path,
        evidence_helpers_path,
        report_helpers_path,
        permutation_helpers_path,
        nested_helpers_path,
        data_helpers_path,
        ranking_helpers_path,
    ]
    files_to_hash = sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    )
    manifest = {
        **native_benchmark_metadata(),
        "analysis": "nested_gold_feature_importance",
        "global_research_decision": global_decision,
        "dataset_path": str(dataset_dir),
        "dataset_fingerprint_sha256": _digest(dataset_dir / "X.csv"),
        "development_prefix_fingerprint_sha256": development_fingerprint,
        "input_sha256": {str(path): _digest(path) for path in input_paths},
        "output_sha256": {
            str(path.relative_to(run_dir)): _digest(path) for path in files_to_hash
        },
        "sample_window": {
            "development_boundary_exclusive": boundary,
            "training_start": dates.iloc[int(final_training_rows.min())].strftime(
                "%Y-%m-%d"
            ),
            "training_end": dates.iloc[int(final_training_rows.max())].strftime(
                "%Y-%m-%d"
            ),
            "training_rows": int(len(final_training_rows)),
            "complete_case_training_rows": complete_train_count,
            "outer_fold_count_by_horizon": {
                str(h): len(_outer_folds(split, h, boundary)) for h in HORIZONS
            },
        },
        "strict_temporal_rule": "origin_index + horizon < 2064; original canonical timeline indices retained",
        "holdout_rows_used_for_selection_or_modeling": 0,
        "feature_definitions": {
            "candidate_columns": list(x.columns),
            "feature_sets": feature_sets,
            "provenance_groups": groups,
        },
        "experiment_configuration": {
            "horizons": list(HORIZONS),
            "outer_folds": 3,
            "inner_folds": 2,
            "selection_rule": "positive permutation importance in all inner folds; one-standard-error candidate size",
            "correlation_threshold": CORRELATION_THRESHOLD,
            "correlation_minimum_pair_count": 30,
            "distance": "1 - abs(Pearson r)",
            "linkage": "average",
            "undefined_correlation_policy": "maximum dissimilarity; singleton at high-correlation cut",
            "permutation_method": "synchronized contiguous block permutation",
            "permutation_repeats": PERMUTATION_REPEATS,
            "block_length": BLOCK_LENGTH,
            "ridge_alpha": 10,
            "autogluon_included": include_autogluon,
            "autogluon_time_limit_seconds": ag_time_limit,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "seed": SEED,
        },
        "code_version": {
            "git_commit": git_version,
            "module_sha256": _digest(code_path),
            "module_dependencies_sha256": {
                str(correlation_helpers_path): _digest(correlation_helpers_path),
                str(evidence_helpers_path): _digest(evidence_helpers_path),
                str(report_helpers_path): _digest(report_helpers_path),
                str(permutation_helpers_path): _digest(permutation_helpers_path),
                str(nested_helpers_path): _digest(nested_helpers_path),
                str(data_helpers_path): _digest(data_helpers_path),
                str(ranking_helpers_path): _digest(ranking_helpers_path),
            },
        },
        "runtime": {
            "python": __import__("platform").python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "phase_one_reference_hashes_not_used_for_fold_selection": reference_hashes,
        "fit_counts": model_counts,
        "figure_files": figure_files,
        "validation_status": {
            "all_outer_rows_within_boundary": True,
            "all_training_target_windows_purged": True,
            "features_frozen_before_outer_prediction": True,
            "same_evaluation_rows_across_feature_sets": True,
        },
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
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
    path = run_research(
        args.dataset,
        args.correlation_reference,
        args.output,
        include_autogluon=not args.skip_autogluon,
        ag_time_limit=args.autogluon_time_limit,
    )
    print(path)


if __name__ == "__main__":
    main()
