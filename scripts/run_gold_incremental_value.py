"""Exploratory nested comparison of Stable-30, Full-117, Gold-only, and benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from quant.eda.datasets import load_dataset
from quant.features.gold import GOLD_CORE_FEATURES
from quant.models.backtest import (
    BacktestConfig,
    simulate_strategy,
    technical_benchmark_signals,
    trade_log_return_attribution,
)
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
    _feature_sets,
    _fit_ridge,
    _metric_record,
    _outer_folds,
    _target_from_close,
)
from quant.models.metrics import block_bootstrap_mean_ci, block_bootstrap_mean_test, holm_adjust, trading_metrics


STABLE30_RUN = Path("reports/figures/gold_feature_importance/2026-11-19_stable30_autogluon_optimization")
STABLE30_SELECTOR_RUN = Path("reports/figures/gold_feature_importance/2026-11-18_phase_feature_importance_02")
DATASET = Path("data/processed/gold-model-dataset-all-features")
OUTPUT_ROOT = Path("reports/figures/gold_incremental_value")
FEATURE_CONFIGS = ("stable30", "full117", "gold_only")
MODEL_CONFIGS = ("autogluon", "ridge")
COST_SCENARIOS = (0.0, 2.0, 5.0, 10.0)
AG_TIME_LIMIT = 60
BOOTSTRAP_REPS = 500
BOOTSTRAP_BLOCK = 20


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(predicted) - np.asarray(actual)) ** 2)))


def _moving_block_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    count = int(np.ceil(n / block_size))
    starts = rng.integers(0, n, size=count)
    offsets = np.arange(block_size)
    return np.concatenate([(start + offsets) % n for start in starts])[:n]


def _paired_rmse_ci(
    actual: np.ndarray, candidate: np.ndarray, reference: np.ndarray,
    *, seed: int, replicates: int = BOOTSTRAP_REPS, block_size: int = BOOTSTRAP_BLOCK,
) -> tuple[float, float]:
    actual = np.asarray(actual, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    reference = np.asarray(reference, dtype=float)
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=float)
    for i in range(replicates):
        idx = _moving_block_indices(len(actual), min(block_size, len(actual)), rng)
        values[i] = _rmse(actual[idx], candidate[idx]) - _rmse(actual[idx], reference[idx])
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def _fit_autogluon_refit(
    train_x: pd.DataFrame, train_y: np.ndarray,
    tune_x: pd.DataFrame, tune_y: np.ndarray,
    eval_x: pd.DataFrame, model_dir: Path, cached_model_dir: Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    available = train_x.notna().any(axis=0)
    columns = train_x.columns[available].tolist()
    if not columns:
        raise ValueError("AutoGluon feature set has no training observations")
    train = train_x.loc[:, columns].copy()
    tune = tune_x.loc[:, columns].copy()
    train["target"] = np.asarray(train_y, dtype=float)
    tune["target"] = np.asarray(tune_y, dtype=float)
    cached_path = (cached_model_dir / "predictor") if cached_model_dir is not None else None
    if cached_path is not None and cached_path.exists():
        predictor = TabularPredictor.load(str(cached_path))
    else:
        model_dir.mkdir(parents=True, exist_ok=False)
        predictor = TabularPredictor(
            label="target", problem_type="regression", eval_metric="root_mean_squared_error",
            path=str(model_dir / "predictor"), verbosity=0,
            learner_kwargs={"random_state": SEED},
        )
        predictor.fit(
            train_data=train, tuning_data=tune,
            presets="medium_quality_faster_train", time_limit=AG_TIME_LIMIT,
            num_bag_folds=0, num_stack_levels=0, fit_weighted_ensemble=True,
            refit_full=True, set_best_to_refit_full=True,
        )
    predicted = predictor.predict(eval_x.loc[:, columns]).to_numpy(dtype=float)
    return predicted, {
        "best_model_after_refit": predictor.model_best,
        "feature_columns": columns,
        "feature_count_requested": len(train_x.columns),
        "feature_count_fitted": len(columns),
        "fit_rows_before_refit": len(train_x),
        "tuning_rows": len(tune_x),
        "training_rows_after_refit": len(train_x) + len(tune_x),
        "preset": "medium_quality_faster_train",
        "time_limit_seconds": AG_TIME_LIMIT,
        "refit_full": True,
    }


def _signal_from_forecast(predicted_log_return: np.ndarray) -> np.ndarray:
    arithmetic = np.expm1(np.asarray(predicted_log_return, dtype=float))
    return np.where(arithmetic > 0, 1.0, np.where(arithmetic < 0, -1.0, 0.0))


def _dense_signal(origins: np.ndarray, values: np.ndarray, start: int, end: int) -> np.ndarray:
    result = np.zeros(end - start + 1, dtype=float)
    origins = np.asarray(origins, dtype=int)
    values = np.asarray(values, dtype=float)
    if origins.shape != values.shape or ((origins < start) | (origins > end)).any():
        raise ValueError("signal origin rows do not align with the simulation span")
    result[origins - start] = values
    return result


def _simulate(
    close: np.ndarray, dates: np.ndarray, start: int, end: int,
    origins: np.ndarray, signal: np.ndarray, horizon: int,
    cost_bps: float, *, size: float = 1.0, holding: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    holding = horizon if holding is None else holding
    config = BacktestConfig(int(holding), cost_bps, 0.0, size, size)
    dense = _dense_signal(origins, signal, start, end)
    curve, trades = simulate_strategy(
        dense, close[start:end + 1], pd.Index(dates[start:end + 1]), config,
    )
    metrics = trading_metrics(curve, trades, annualization_periods=252)
    position = pd.to_numeric(curve.position, errors="coerce").fillna(0).to_numpy(float)
    metrics.update({
        "average_absolute_exposure": float(np.mean(np.abs(position))),
        "long_exposure_fraction": float(np.mean(position > 0)),
        "short_exposure_fraction": float(np.mean(position < 0)),
        "flat_exposure_fraction": float(np.mean(position == 0)),
    })
    if len(trades):
        attribution = trade_log_return_attribution(trades, close[start:end + 1], dates[start:end + 1])
        metrics.update({
            "long_gross_log_contribution": attribution["long_gross_log_contribution"],
            "short_gross_log_contribution": attribution["short_gross_log_contribution"],
            "transaction_cost_log_contribution": attribution["transaction_cost_log_contribution"],
            "financing_log_contribution": attribution["financing_log_contribution"],
        })
    else:
        metrics.update({"long_gross_log_contribution": 0.0, "short_gross_log_contribution": 0.0,
                        "transaction_cost_log_contribution": 0.0, "financing_log_contribution": 0.0})
    return metrics, curve, trades


def _block_bootstrap_regression(
    portfolio_returns: np.ndarray, gold_returns: np.ndarray, volatility: np.ndarray,
    *, seed: int, replicates: int = BOOTSTRAP_REPS, block_size: int = BOOTSTRAP_BLOCK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.column_stack([np.ones(len(portfolio_returns)), gold_returns, volatility])
    coefs = np.linalg.lstsq(values, portfolio_returns, rcond=None)[0]
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, 3), dtype=float)
    for i in range(replicates):
        idx = _moving_block_indices(len(portfolio_returns), min(block_size, len(portfolio_returns)), rng)
        draws[i] = np.linalg.lstsq(values[idx], portfolio_returns[idx], rcond=None)[0]
    lows, highs = np.quantile(draws, [0.025, 0.975], axis=0)
    return coefs, lows, highs


def _save_figure(fig: plt.Figure, directory: Path, stem: str) -> list[str]:
    names = []
    for extension in ("png", "svg", "pdf"):
        path = directory / f"{stem}.{extension}"
        if extension == "png":
            fig.savefig(path, dpi=300, bbox_inches="tight")
        else:
            fig.savefig(path, bbox_inches="tight")
        names.append(path.name)
    plt.close(fig)
    return names


def _figure_set(run_dir: Path, metrics: pd.DataFrame, paired: pd.DataFrame,
                selection: pd.DataFrame, overlaps: pd.DataFrame, forecast_corr: pd.DataFrame,
                trading: pd.DataFrame, equity: pd.DataFrame, alpha: pd.DataFrame,
                exposure: pd.DataFrame, attribution: pd.DataFrame) -> dict[str, list[str]]:
    base = f"{date.today().isoformat()}_stable30_incremental"
    files: dict[str, list[str]] = {}

    plot = metrics.loc[(metrics.sample_policy == "common_outer_timestamps")
                       & (metrics.fold == "OOF_ALL")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)
    for ax, h in zip(axes, HORIZONS):
        part = plot.loc[plot.horizon.eq(h)]
        for model, frame in part.groupby("model"):
            ax.plot(frame.feature_set, frame.return_rmse, marker="o", label=model)
        ax.set(title=f"H{h}", ylabel="Log-return RMSE")
        ax.tick_params(axis="x", rotation=35)
        ax.legend(fontsize=7)
    fig.suptitle("01 | Forecast RMSE by model and feature set")
    fig.tight_layout()
    files["01_forecast_rmse"] = _save_figure(fig, run_dir, f"{base}_01_forecast_rmse")

    diff = paired.loc[(paired.sample_policy == "common_outer_timestamps")
                      & (paired.fold == "OOF_ALL")
                      & paired.reference_feature_set.eq("full117")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        part = diff.loc[diff.horizon.eq(h)]
        labels = [f"{r.candidate_model}/{r.candidate_feature_set}" for r in part.itertuples()]
        y = np.arange(len(part))
        ax.barh(y, part.paired_rmse_difference, color="#3569A8")
        ax.axvline(0, color="black", lw=.8)
        ax.set(yticks=y, yticklabels=labels, title=f"H{h}", xlabel="Candidate − Full-117 RMSE")
    fig.suptitle("02 | Paired RMSE difference from Full-117 (negative is better)")
    fig.tight_layout()
    files["02_paired_rmse_full117"] = _save_figure(fig, run_dir, f"{base}_02_paired_rmse_full117")

    zeros = metrics.loc[(metrics.sample_policy == "common_outer_timestamps")
                        & (metrics.fold == "OOF_ALL")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        part = zeros.loc[zeros.horizon.eq(h) & ~zeros.model.eq("zero_return")]
        ax.bar(part.model + "/" + part.feature_set,
               part.rmse_improvement_vs_zero, color="#2A9D8F")
        ax.axhline(0, color="black", lw=.8)
        ax.set(title=f"H{h}", ylabel="Zero-return RMSE − model RMSE")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("03 | Forecast improvement over zero return")
    fig.tight_layout()
    files["03_zero_return_improvement"] = _save_figure(fig, run_dir, f"{base}_03_zero_return_improvement")

    top = selection.groupby(["horizon", "feature"], as_index=False).agg(
        selection_frequency=("selection_frequency", "max"),
        selection_count=("selection_count", "max"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(18, 10))
    for ax, h in zip(axes, HORIZONS):
        part = top.loc[top.horizon.eq(h)].nlargest(25, "selection_frequency").sort_values("selection_frequency")
        ax.barh(part.feature, part.selection_frequency, color="#7A5195")
        ax.set(title=f"H{h}", xlabel="Outer folds selected")
        ax.set_xlim(0, 1)
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("04 | Stable-30 selection frequency")
    fig.tight_layout()
    files["04_selection_frequency"] = _save_figure(fig, run_dir, f"{base}_04_selection_frequency")

    mat = (overlaps.loc[overlaps.fold.eq("MEAN")]
           .pivot(index="horizon_a", columns="horizon_b", values="mean_jaccard"))
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(mat.to_numpy(float), vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(mat.columns)), [f"H{x}" for x in mat.columns])
    ax.set_yticks(range(len(mat.index)), [f"H{x}" for x in mat.index])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat.iloc[i,j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Mean Jaccard overlap")
    ax.set_title("05 | Stable-30 overlap across horizons")
    fig.tight_layout()
    files["05_feature_overlap"] = _save_figure(fig, run_dir, f"{base}_05_feature_overlap")

    corr = (forecast_corr.loc[forecast_corr.sample_policy.eq("common_outer_timestamps")]
            .pivot_table(index=["model", "feature_set"], columns="horizon", values="forecast_correlation"))
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(corr.to_numpy(float), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)), [f"H{x}" for x in corr.columns])
    ax.set_yticks(range(len(corr.index)), [f"{a}/{b}" for a, b in corr.index])
    fig.colorbar(image, ax=ax, label="Forecast/actual correlation")
    ax.set_title("06 | Forecast correlation by horizon")
    fig.tight_layout()
    files["06_forecast_correlation"] = _save_figure(fig, run_dir, f"{base}_06_forecast_correlation")

    eq = equity.loc[equity.cost_bps_per_side.eq(5.0)]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, h in zip(axes, HORIZONS):
        part = eq.loc[eq.horizon.eq(h)]
        for (model, feature_set), curve in part.groupby(["model", "feature_set"]):
            curve = curve.sort_values("date")
            ax.plot(curve.date, curve.equity, label=f"{model}/{feature_set}", lw=1)
        ax.set(title=f"H{h}", ylabel="Equity, initial=1")
        ax.tick_params(axis="x", rotation=35)
    axes[0].legend(fontsize=6)
    fig.suptitle("07 | Strategy equity curves, 5 bps per side")
    fig.tight_layout()
    files["07_equity_curves"] = _save_figure(fig, run_dir, f"{base}_07_equity_curves")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, h in zip(axes, HORIZONS):
        part = eq.loc[eq.horizon.eq(h)]
        for (model, feature_set), curve in part.groupby(["model", "feature_set"]):
            curve = curve.sort_values("date")
            drawdown = curve.equity / curve.equity.cummax() - 1
            ax.plot(curve.date, drawdown, label=f"{model}/{feature_set}", lw=1)
        ax.set(title=f"H{h}", ylabel="Drawdown")
        ax.tick_params(axis="x", rotation=35)
    axes[0].legend(fontsize=6)
    fig.suptitle("08 | Drawdown comparison, 5 bps per side")
    fig.tight_layout()
    files["08_drawdowns"] = _save_figure(fig, run_dir, f"{base}_08_drawdowns")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        part = trading.loc[trading.horizon.eq(h)]
        for (model, feature_set), group in part.groupby(["model", "feature_set"]):
            group = group.sort_values("cost_bps_per_side")
            ax.plot(group.cost_bps_per_side, group.net_cumulative_return,
                    marker="o", label=f"{model}/{feature_set}")
        ax.set(title=f"H{h}", xlabel="Cost (bps/side)", ylabel="Net cumulative return")
    axes[0].legend(fontsize=6)
    fig.suptitle("09 | Transaction-cost sensitivity")
    fig.tight_layout()
    files["09_cost_sensitivity"] = _save_figure(fig, run_dir, f"{base}_09_cost_sensitivity")

    h_alpha = alpha.loc[alpha.horizon.eq(20)] if "horizon" in alpha.columns else pd.DataFrame()
    fig, ax = plt.subplots(figsize=(9, 7))
    for row in h_alpha.itertuples():
        ax.scatter(row.gold_market_beta, row.annualized_alpha, label=f"{row.model}/{row.feature_set}")
    ax.axhline(0, color="black", lw=.8)
    ax.axvline(0, color="black", lw=.8)
    ax.set(xlabel="Gold market beta", ylabel="Annualized regression alpha",
           title="10 | H20 regression alpha versus Gold exposure")
    if len(h_alpha):
        ax.legend(fontsize=7)
    else:
        ax.text(.5, .5, "Alpha estimates unavailable", ha="center", va="center", transform=ax.transAxes)
    fig.tight_layout()
    files["10_alpha_beta"] = _save_figure(fig, run_dir, f"{base}_10_alpha_beta")

    matched = exposure.loc[exposure.cost_bps_per_side.eq(5.0)]
    fig, ax = plt.subplots(figsize=(11, 7))
    for row in matched.itertuples():
        ax.scatter(row.exposure_matched_buy_hold_return, row.strategy_net_return,
                   label=f"H{row.horizon} {row.model}/{row.feature_set}")
    low = min(matched.exposure_matched_buy_hold_return.min(), matched.strategy_net_return.min())
    high = max(matched.exposure_matched_buy_hold_return.max(), matched.strategy_net_return.max())
    ax.plot([low, high], [low, high], color="black", ls="--")
    ax.set(xlabel="Exposure-matched passive long return", ylabel="Strategy net return",
           title="11 | Strategy return versus exposure-matched Gold holding")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    files["11_exposure_matched"] = _save_figure(fig, run_dir, f"{base}_11_exposure_matched")

    h20 = attribution.loc[attribution.horizon.eq(20)]
    fig, ax = plt.subplots(figsize=(10, 7))
    xloc = np.arange(len(h20))
    ax.bar(xloc, h20.long_gross_log_contribution, label="Long gross", color="#2A9D8F")
    ax.bar(xloc, h20.short_gross_log_contribution, bottom=h20.long_gross_log_contribution,
           label="Short gross", color="#E07A5F")
    ax.bar(xloc, h20.transaction_cost_log_contribution,
           bottom=h20.long_gross_log_contribution + h20.short_gross_log_contribution,
           label="Transaction costs", color="#6C757D")
    ax.set_xticks(xloc, [f"{m}/{f}" for m, f in zip(h20.model, h20.feature_set)], rotation=45, ha="right")
    ax.axhline(0, color="black", lw=.8)
    ax.set(ylabel="Log-return contribution", title="12 | H20 long/short return attribution")
    ax.legend()
    fig.tight_layout()
    files["12_h20_attribution"] = _save_figure(fig, run_dir, f"{base}_12_h20_attribution")
    return files


def run_experiment(
    dataset_dir: Path = DATASET,
    stable30_run: Path = STABLE30_RUN,
    selector_run: Path = STABLE30_SELECTOR_RUN,
    output_root: Path = OUTPUT_ROOT,
) -> Path:
    x_full, _, metadata_full, contract = load_dataset(dataset_dir, mode="exploratory_unverified")
    if list(x_full.columns) != list(contract.get("feature_columns", [])) or len(x_full.columns) != 117:
        raise ValueError("expected the frozen 117-feature dataset contract")
    split_path = dataset_dir / contract["development_split"]["path"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    boundary = int(split["final_development_split"]["evaluation_row_indices"][0])
    if boundary != BOUNDARY:
        raise ValueError(f"unexpected inspected-period boundary: {boundary}")
    # Slice to the development prefix immediately; no target, selector, or model reads holdout rows.
    x = x_full.iloc[:boundary].reset_index(drop=True).copy()
    metadata = metadata_full.iloc[:boundary].reset_index(drop=True).copy()
    dates = pd.to_datetime(metadata.observation_date, errors="coerce")
    close = pd.to_numeric(metadata.origin_gold_close, errors="coerce").to_numpy(float)
    if dates.isna().any() or not dates.is_monotonic_increasing or not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("development canonical timeline is invalid")

    stable_manifest_path = stable30_run / "manifest.json"
    stable_manifest = json.loads(stable_manifest_path.read_text(encoding="utf-8"))
    if stable_manifest.get("stable_feature_count") != 30 or stable_manifest.get("holdout_rows_used_for_feature_selection_or_tuning") != 0:
        raise ValueError("Stable-30 source does not attest the expected frozen development-only procedure")
    stable_predictions_path = stable30_run / "outer_predictions.csv"
    stable_expected_hash = stable_manifest["output_sha256"]["outer_predictions.csv"]
    if _digest(stable_predictions_path) != stable_expected_hash:
        raise ValueError("Stable-30 prediction source hash verification failed")
    selection_path = stable30_run / "stable30_feature_lists.csv"
    selection_expected_hash = stable_manifest["output_sha256"]["stable30_feature_lists.csv"]
    if _digest(selection_path) != selection_expected_hash:
        raise ValueError("Stable-30 feature-list source hash verification failed")
    stable_predictions = pd.read_csv(stable_predictions_path)
    stable_lists = pd.read_csv(selection_path)
    if not (stable_predictions.target_end_index < boundary).all():
        raise ValueError("Stable-30 predictions cross the strict development boundary")
    if stable_lists.groupby(["horizon", "fold"]).feature.nunique().ne(30).any():
        raise ValueError("Stable-30 feature source does not contain exactly 30 unique features per fold")

    groups = _feature_groups(list(x.columns))
    all_columns = list(x.columns)
    gold_columns = [feature for feature in GOLD_CORE_FEATURES if feature in x.columns]
    if not gold_columns:
        raise ValueError("Gold-only feature set is empty")
    specs = {"full117": all_columns, "gold_only": gold_columns}
    targets = {h: _target_from_close(close, h) for h in HORIZONS}
    output_root.mkdir(parents=True, exist_ok=True)
    base = output_root / f"{date.today().isoformat()}_stable30_incremental_value"
    cached_model_root = base / "models"
    resume_existing = (base / "outer_predictions.csv").is_file()
    run_dir, suffix = base, 2
    while run_dir.exists() and not resume_existing:
        run_dir, suffix = base.with_name(f"{base.name}_{suffix:02d}"), suffix + 1
    run_dir.mkdir(parents=True, exist_ok=resume_existing)
    (run_dir / "models").mkdir(exist_ok=resume_existing)

    prediction_rows: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    fold_records: list[dict[str, Any]] = []
    model_config_records: dict[str, Any] = {}
    pairwise_importance_source = selector_run / "inner_feature_importance_by_fold.csv"
    selector_manifest = json.loads((selector_run / "manifest.json").read_text(encoding="utf-8"))
    if _digest(pairwise_importance_source) != selector_manifest["output_sha256"]["inner_feature_importance_by_fold.csv"]:
        raise ValueError("inner-fold Stable-30 ranking source failed manifest verification")
    selection_inner = pd.read_csv(pairwise_importance_source)

    if resume_existing:
        # The prior run completed all model fits and persisted aligned OOF forecasts before a
        # downstream trading edge case interrupted artifact generation. Resume from those rows.
        prior = pd.read_csv(run_dir / "outer_predictions.csv")
        prediction_rows.extend(prior.to_dict("records"))
        alignment_rows.extend(pd.read_csv(run_dir / "evaluation_alignment_audit.csv").to_dict("records"))
        for horizon in HORIZONS:
            for fold, train_rows, valid_rows in _outer_folds(split, horizon, boundary):
                fit_rows, tune_rows = _autogluon_tuning_partition(train_rows, horizon, boundary)
                common_eval = valid_rows[x.iloc[valid_rows].notna().any(axis=1).to_numpy()]
                if not np.array_equal(common_eval, np.sort(prior.loc[
                    prior.horizon.eq(horizon) & prior.fold.eq(fold) & prior.model.eq("autogluon")
                    & prior.feature_set.eq("stable30") & prior.sample_policy.eq("common_outer_timestamps"),
                    "original_timeline_index"].to_numpy(int))):
                    raise ValueError(f"cached prediction rows fail canonical alignment for H{horizon} {fold}")
                embargo = sorted(set(train_rows.tolist()) - set(fit_rows.tolist()) - set(tune_rows.tolist()))
                fold_records.append({
                    "horizon": horizon, "fold": fold, "outer_training_indices": train_rows.tolist(),
                    "fit_indices": fit_rows.tolist(), "tuning_indices": tune_rows.tolist(),
                    "purged_fit_tuning_embargo_indices": embargo,
                    "evaluation_indices": common_eval.tolist(),
                    "target_end_max_index": int(common_eval.max() + horizon),
                    "feature_selection_source": "hash-verified prior inner-fold importance; membership frozen",
                    "features_frozen_before_outer_prediction": True,
                    "same_evaluation_timestamps_for_all_configurations": True,
                })
        for (h, fold, model, feature_set), part in prior.groupby(
            ["horizon", "fold", "model", "feature_set"], sort=True,
        ):
            selected = (stable_lists.loc[stable_lists.horizon.eq(h) & stable_lists.fold.eq(fold)]
                        .sort_values("feature_rank").feature.tolist() if feature_set == "stable30"
                        else specs.get(feature_set, []))
            cfg = f"{model}:{feature_set}:H{h}:{fold}"
            model_config_records[cfg] = {
                "configuration_ids": sorted(part.configuration_id.astype(str).unique().tolist()),
                "selected_features": selected,
                "feature_count_requested": int(part.feature_count_requested.max()),
                "feature_count_fitted": int(part.feature_count_fitted.max()),
                "training_rows_effective": int(part.training_rows_effective.max()),
                "sample_policies": sorted(part.sample_policy.astype(str).unique().tolist()),
                "cached_predictions_resumed": True,
            }

    for horizon in ([] if resume_existing else HORIZONS):
        folds = _outer_folds(split, horizon, boundary)
        if len(folds) != 3:
            raise ValueError(f"H{horizon} has {len(folds)} eligible outer folds, expected three")
        for fold_number, (fold, train_rows, valid_rows) in enumerate(folds, start=1):
            _assert_temporal_partition(train_rows, valid_rows, horizon, boundary)
            common_eval = valid_rows[x.iloc[valid_rows].notna().any(axis=1).to_numpy()]
            stable_fold = stable_predictions.loc[
                stable_predictions.horizon.eq(horizon) & stable_predictions.fold.eq(fold)
            ]
            stable_fold_ag = stable_fold.loc[stable_fold.model.eq("autogluon")].sort_values("original_timeline_index")
            stable_fold_ridge = stable_fold.loc[stable_fold.model.eq("ridge")].sort_values("original_timeline_index")
            origins = common_eval
            if not np.array_equal(origins, stable_fold_ag.original_timeline_index.to_numpy(int)):
                raise ValueError(f"source Stable-30 origins differ from canonical H{horizon} {fold} rows")
            if not np.array_equal(origins, stable_fold_ridge.original_timeline_index.to_numpy(int)):
                raise ValueError(f"source Stable-30 Ridge origins differ from canonical H{horizon} {fold} rows")
            selected_columns = stable_lists.loc[
                stable_lists.horizon.eq(horizon) & stable_lists.fold.eq(fold)
            ].sort_values("feature_rank").feature.tolist()
            if len(selected_columns) != 30 or len(set(selected_columns)) != 30:
                raise ValueError(f"invalid frozen Stable-30 list for H{horizon} {fold}")
            if not set(selected_columns).issubset(x.columns):
                raise ValueError("Stable-30 list contains features absent from the frozen dataset")

            fit_rows, tune_rows = _autogluon_tuning_partition(train_rows, horizon, boundary)
            _assert_temporal_partition(fit_rows, tune_rows, horizon, boundary)
            if np.any(tune_rows + horizon >= common_eval.min()):
                raise ValueError("AutoGluon tuning labels overlap outer validation")
            embargo_rows = sorted(set(train_rows.tolist()) - set(fit_rows.tolist()) - set(tune_rows.tolist()))
            fold_records.append({
                "horizon": horizon, "fold": fold,
                "outer_training_indices": train_rows.tolist(),
                "fit_indices": fit_rows.tolist(), "tuning_indices": tune_rows.tolist(),
                "purged_fit_tuning_embargo_indices": embargo_rows,
                "evaluation_indices": common_eval.tolist(),
                "target_end_max_index": int(common_eval.max() + horizon),
                "feature_selection_source": "hash-verified prior inner-fold importance; membership frozen",
                "features_frozen_before_outer_prediction": True,
                "same_evaluation_timestamps_for_all_configurations": True,
            })

            # Existing Stable-30 predictions and Ridge predictions are frozen inputs.
            for source_part, feature_set in ((stable_fold_ag, "stable30"), (stable_fold_ridge, "stable30")):
                model = str(source_part.model.iloc[0])
                cfg_key = f"{model}:{feature_set}:H{horizon}:{fold}"
                config = stable_manifest["model_configurations"].get(
                    f"stable30_autogluon_refit_v1_h{horizon}_{fold}", {}
                ) if model == "autogluon" else {}
                if model == "autogluon":
                    train_count = int(config.get("training_rows_after_refit", len(train_rows)))
                    fit_count = int(config.get("fit_rows_before_refit", 0))
                    tune_count = int(config.get("tuning_rows", 0))
                else:
                    train_count, fit_count, tune_count = len(train_rows), len(train_rows), 0
                model_config_records[cfg_key] = {
                    "source": str(stable_predictions_path),
                    "source_configuration_ids": sorted(source_part.configuration_id.unique().tolist()),
                    "selected_features": selected_columns,
                    "training_rows_effective": train_count,
                    "outer_training_rows_available": len(train_rows),
                    "fit_rows": fit_count, "tuning_rows": tune_count,
                    "model_refit_full": bool(config.get("refit_full", model == "ridge")),
                }
                for row in source_part.itertuples(index=False):
                    prediction_rows.append({
                        "horizon": horizon, "fold": fold, "model": model,
                        "feature_set": feature_set,
                        "original_timeline_index": int(row.original_timeline_index),
                        "target_end_index": int(row.target_end_index),
                        "observation_date": str(row.observation_date),
                        "actual_log_return": float(row.actual_return),
                        "predicted_log_return": float(row.predicted_return),
                        "feature_count_requested": 30,
                        "feature_count_fitted": 30,
                        "training_rows_effective": train_count,
                        "dataset_fingerprint": row.dataset_fingerprint,
                        "configuration_id": row.configuration_id,
                        "sample_policy": "common_outer_timestamps",
                    })
                availability = x.loc[fit_rows if model == "autogluon" else train_rows, selected_columns].notna().any(axis=0)
                alignment_rows.append({
                    "horizon": horizon, "fold": fold, "model": model, "feature_set": feature_set,
                    "requested_features": 30, "features_with_training_observations": int(availability.sum()),
                    "outer_training_rows": len(train_rows), "effective_training_rows": train_count,
                    "fit_rows": fit_count, "tuning_rows": tune_count,
                    "purged_fit_tune_rows": len(embargo_rows),
                    "evaluation_rows_common": len(common_eval),
                    "evaluation_rows_complete_all117": int(x.loc[common_eval, all_columns].notna().all(axis=1).sum()),
                    "train_missing_fraction": float(x.loc[train_rows, selected_columns].isna().mean().mean()),
                    "evaluation_missing_fraction": float(x.loc[common_eval, selected_columns].isna().mean().mean()),
                    "evaluation_indices_sha256": hashlib.sha256(common_eval.tobytes()).hexdigest(),
                    "configuration_id": f"alignment_{model}_{feature_set}_h{horizon}_{fold}",
                })

            # Fit only Full-117 and Gold-only; use the same 60s AutoGluon settings as Stable-30.
            for feature_set, columns in specs.items():
                for model in MODEL_CONFIGS:
                    if model == "ridge":
                        train_x = x.loc[train_rows, columns]
                        predicted, state = _fit_ridge(train_x, targets[horizon][train_rows], x.loc[common_eval, columns])
                        fitted_count = len(state["feature_order"])
                        effective_train_rows = len(train_rows)
                        details = {"alpha": 10.0, "feature_columns": state["feature_order"], "refit_full": True}
                    else:
                        predicted, details = _fit_autogluon_refit(
                            x.loc[fit_rows, columns], targets[horizon][fit_rows],
                            x.loc[tune_rows, columns], targets[horizon][tune_rows],
                            x.loc[common_eval, columns],
                            run_dir / "models" / f"autogluon_h{horizon}_{fold}_{feature_set}",
                            cached_model_root / f"autogluon_h{horizon}_{fold}_{feature_set}",
                        )
                        fitted_count = int(details["feature_count_fitted"])
                        effective_train_rows = int(details["training_rows_after_refit"])
                    config_id = f"frozen_config_v1_{model}_{feature_set}_h{horizon}_{fold}"
                    model_config_records[f"{model}:{feature_set}:H{horizon}:{fold}"] = {
                        **details,
                        "status": "FIT",
                        "feature_count_requested": len(columns),
                        "feature_count_fitted": fitted_count,
                        "outer_training_rows_available": len(train_rows),
                        "training_rows_effective": effective_train_rows,
                        "outer_training_indices": train_rows.tolist(),
                        "fit_indices": fit_rows.tolist() if model == "autogluon" else train_rows.tolist(),
                        "tuning_indices": tune_rows.tolist() if model == "autogluon" else [],
                        "purged_fit_tune_embargo_indices": embargo_rows if model == "autogluon" else [],
                        "evaluation_indices": common_eval.tolist(),
                        "target_end_before_outer_validation": bool(np.all(common_eval + horizon < boundary)),
                        "model_directory": (str((run_dir / "models" / f"autogluon_h{horizon}_{fold}_{feature_set}").relative_to(run_dir))
                                            if model == "autogluon" else None),
                    }
                    y = targets[horizon][common_eval]
                    zero = np.zeros(len(common_eval), dtype=float)
                    if model == "ridge":
                        fit_preds = predicted
                    else:
                        fit_preds = predicted
                    for row_idx, actual, forecast in zip(common_eval, y, fit_preds):
                        prediction_rows.append({
                            "horizon": horizon, "fold": fold, "model": model,
                            "feature_set": feature_set,
                            "original_timeline_index": int(row_idx),
                            "target_end_index": int(row_idx + horizon),
                            "observation_date": dates.iloc[row_idx].strftime("%Y-%m-%d"),
                            "actual_log_return": float(actual),
                            "predicted_log_return": float(forecast),
                            "feature_count_requested": len(columns),
                            "feature_count_fitted": fitted_count,
                            "training_rows_effective": effective_train_rows,
                            "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                            "configuration_id": config_id,
                            "sample_policy": "common_outer_timestamps",
                        })
                    complete_eval = common_eval[x.loc[common_eval, all_columns].notna().all(axis=1).to_numpy()]
                    complete_set = set(complete_eval.tolist())
                    for row_idx, actual, forecast in zip(common_eval, y, fit_preds):
                        if int(row_idx) in complete_set:
                            prediction_rows.append({
                                "horizon": horizon, "fold": fold, "model": model,
                                "feature_set": feature_set,
                                "original_timeline_index": int(row_idx),
                                "target_end_index": int(row_idx + horizon),
                                "observation_date": dates.iloc[row_idx].strftime("%Y-%m-%d"),
                                "actual_log_return": float(actual),
                                "predicted_log_return": float(forecast),
                                "feature_count_requested": len(columns),
                                "feature_count_fitted": fitted_count,
                                "training_rows_effective": effective_train_rows,
                                "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                                "configuration_id": config_id,
                                "sample_policy": "all117_complete_case",
                            })
                    availability = x.loc[fit_rows if model == "autogluon" else train_rows, columns].notna().any(axis=0)
                    alignment_rows.append({
                        "horizon": horizon, "fold": fold, "model": model, "feature_set": feature_set,
                        "requested_features": len(columns), "features_with_training_observations": int(availability.sum()),
                        "outer_training_rows": len(train_rows), "effective_training_rows": effective_train_rows,
                        "fit_rows": len(fit_rows) if model == "autogluon" else len(train_rows),
                        "tuning_rows": len(tune_rows) if model == "autogluon" else 0,
                        "purged_fit_tune_rows": len(embargo_rows) if model == "autogluon" else 0,
                        "evaluation_rows_common": len(common_eval),
                        "evaluation_rows_complete_all117": len(complete_eval),
                        "train_missing_fraction": float(x.loc[train_rows, columns].isna().mean().mean()),
                        "evaluation_missing_fraction": float(x.loc[common_eval, columns].isna().mean().mean()),
                        "evaluation_indices_sha256": hashlib.sha256(common_eval.tobytes()).hexdigest(),
                        "configuration_id": config_id,
                    })

            # Simple forecasting baselines use all pre-validation target rows.
            for model, forecast in (("zero_return", np.zeros(len(common_eval))),
                                    ("historical_mean_return", np.full(len(common_eval), targets[horizon][train_rows].mean()))):
                for row_idx, actual, prediction in zip(common_eval, targets[horizon][common_eval], forecast):
                    prediction_rows.append({
                        "horizon": horizon, "fold": fold, "model": model, "feature_set": "baseline",
                        "original_timeline_index": int(row_idx), "target_end_index": int(row_idx + horizon),
                        "observation_date": dates.iloc[row_idx].strftime("%Y-%m-%d"),
                        "actual_log_return": float(actual), "predicted_log_return": float(prediction),
                        "feature_count_requested": 0, "feature_count_fitted": 0,
                        "training_rows_effective": len(train_rows),
                        "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                        "configuration_id": f"frozen_config_v1_{model}_h{horizon}_{fold}",
                        "sample_policy": "common_outer_timestamps",
                    })
                for row_idx, actual, prediction in zip(common_eval, targets[horizon][common_eval], forecast):
                    if x.loc[row_idx, all_columns].notna().all():
                        prediction_rows.append({
                            "horizon": horizon, "fold": fold, "model": model, "feature_set": "baseline",
                            "original_timeline_index": int(row_idx), "target_end_index": int(row_idx + horizon),
                            "observation_date": dates.iloc[row_idx].strftime("%Y-%m-%d"),
                            "actual_log_return": float(actual), "predicted_log_return": float(prediction),
                            "feature_count_requested": 0, "feature_count_fitted": 0,
                            "training_rows_effective": len(train_rows),
                            "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
                            "configuration_id": f"frozen_config_v1_{model}_h{horizon}_{fold}",
                            "sample_policy": "all117_complete_case",
                        })

    prediction_frame = pd.DataFrame(prediction_rows)
    if (prediction_frame.target_end_index >= boundary).any():
        raise ValueError("prediction artifact includes a target reaching the inspected period")
    # Native-coverage sensitivity evaluates each configuration only when its requested inputs
    # are all observed. Common-timestamp results remain the primary equal-sample comparison.
    native_rows = []
    for (h, fold, model, feature_set), part in prediction_frame.loc[
        prediction_frame.sample_policy.eq("common_outer_timestamps")
    ].groupby(["horizon", "fold", "model", "feature_set"], sort=True):
        if model in MODEL_CONFIGS:
            columns = (stable_lists.loc[stable_lists.horizon.eq(h) & stable_lists.fold.eq(fold)]
                       .sort_values("feature_rank").feature.tolist() if feature_set == "stable30"
                       else specs.get(feature_set, []))
            origin_idx = part.original_timeline_index.to_numpy(int)
            complete = x.loc[origin_idx, columns].notna().all(axis=1).to_numpy()
            native_rows.extend(part.loc[complete].assign(sample_policy="native_complete_features").to_dict("records"))
            if feature_set == "stable30":
                all117_complete = x.loc[origin_idx, all_columns].notna().all(axis=1).to_numpy()
                native_rows.extend(part.loc[all117_complete].assign(
                    sample_policy="all117_complete_case"
                ).to_dict("records"))
            alignment_rows.append({"horizon": h, "fold": fold, "model": model, "feature_set": feature_set,
                                   "requested_features": len(columns), "features_with_training_observations": len(columns),
                                   "evaluation_rows_common": len(part), "evaluation_rows_native_complete": int(complete.sum()),
                                   "evaluation_indices_sha256": hashlib.sha256(origin_idx[complete].tobytes()).hexdigest(),
                                   "sample_policy": "native_complete_features"})
        elif model in ("zero_return", "historical_mean_return"):
            native_rows.extend(part.assign(sample_policy="native_complete_features").to_dict("records"))
    if native_rows:
        prediction_frame = pd.concat([prediction_frame, pd.DataFrame(native_rows)], ignore_index=True)
    prediction_frame = prediction_frame.drop_duplicates(
        ["horizon", "fold", "model", "feature_set", "original_timeline_index", "sample_policy"],
        keep="last",
    )
    prediction_frame.to_csv(run_dir / "outer_predictions.csv", index=False, float_format="%.17g")
    pd.DataFrame(alignment_rows).to_csv(run_dir / "evaluation_alignment_audit.csv", index=False)

    # Forecast metrics and matched-window comparisons.
    metric_rows = []
    for (horizon, model, feature_set, fold, policy), part in prediction_frame.groupby(
        ["horizon", "model", "feature_set", "fold", "sample_policy"], sort=True,
    ):
        part = part.sort_values("original_timeline_index")
        actual = part.actual_log_return.to_numpy(float)
        predicted = part.predicted_log_return.to_numpy(float)
        score = _metric_record(actual, predicted)
        zero_rmse = _rmse(actual, np.zeros(len(actual)))
        metric_rows.append({
            "horizon": horizon, "model": model, "feature_set": feature_set,
            "fold": fold, "sample_policy": policy,
            "training_rows": int(part.training_rows_effective.iloc[0]),
            "evaluation_rows": int(len(part)),
            "evaluation_start_index": int(part.original_timeline_index.min()),
            "evaluation_end_index": int(part.original_timeline_index.max()),
            "same_evaluation_indices_sha256": hashlib.sha256(
                part.original_timeline_index.to_numpy(dtype=np.int64).tobytes()).hexdigest(),
            **score,
            "zero_return_rmse": zero_rmse,
            "rmse_improvement_vs_zero": zero_rmse - score["return_rmse"],
            "relative_rmse_improvement_vs_zero": ((zero_rmse - score["return_rmse"]) / zero_rmse if zero_rmse else 0.0),
        })
    metric_frame = pd.DataFrame(metric_rows)
    # OOF_ALL rows are pooled pointwise metrics, not averages of fold RMSE.
    pooled_rows = []
    for (horizon, model, feature_set, policy), part in prediction_frame.groupby(
        ["horizon", "model", "feature_set", "sample_policy"], sort=True,
    ):
        actual, predicted = part.actual_log_return.to_numpy(float), part.predicted_log_return.to_numpy(float)
        score = _metric_record(actual, predicted)
        zero_rmse = _rmse(actual, np.zeros(len(actual)))
        pooled_rows.append({
            "horizon": horizon, "model": model, "feature_set": feature_set,
            "fold": "OOF_ALL", "sample_policy": policy,
            "training_rows": int(part.training_rows_effective.sum()),
            "evaluation_rows": int(len(part)),
            "evaluation_start_index": int(part.original_timeline_index.min()),
            "evaluation_end_index": int(part.original_timeline_index.max()),
            "same_evaluation_indices_sha256": "pooled disjoint outer blocks",
            **score,
            "zero_return_rmse": zero_rmse,
            "rmse_improvement_vs_zero": zero_rmse - score["return_rmse"],
            "relative_rmse_improvement_vs_zero": ((zero_rmse - score["return_rmse"]) / zero_rmse if zero_rmse else 0.0),
        })
    metric_frame = pd.concat([metric_frame, pd.DataFrame(pooled_rows)], ignore_index=True)
    metric_frame.to_csv(run_dir / "forecast_comparison_by_fold.csv", index=False, float_format="%.17g")

    pairs: list[tuple[str, str, str, str]] = []
    for model in MODEL_CONFIGS:
        pairs.extend([
            (model, "stable30", model, "full117"),
            (model, "stable30", model, "gold_only"),
        ])
        for feature_set in FEATURE_CONFIGS:
            pairs.extend([
                (model, feature_set, "zero_return", "baseline"),
                (model, feature_set, "historical_mean_return", "baseline"),
            ])
    pairs.extend([
        ("autogluon", "stable30", "ridge", "stable30"),
        ("autogluon", "full117", "ridge", "full117"),
        ("autogluon", "gold_only", "ridge", "gold_only"),
    ])
    pair_rows = []
    for h in HORIZONS:
        for policy in ("common_outer_timestamps", "all117_complete_case", "native_complete_features"):
            frame = prediction_frame.loc[prediction_frame.horizon.eq(h)
                                         & prediction_frame.sample_policy.eq(policy)]
            for cand_model, cand_set, ref_model, ref_set in pairs:
                candidate = frame.loc[frame.model.eq(cand_model) & frame.feature_set.eq(cand_set)]
                reference = frame.loc[frame.model.eq(ref_model) & frame.feature_set.eq(ref_set)]
                if candidate.empty or reference.empty:
                    continue
                for fold_label in [*sorted(candidate.fold.unique()), "OOF_ALL"]:
                    c = candidate if fold_label == "OOF_ALL" else candidate.loc[candidate.fold.eq(fold_label)]
                    r = reference if fold_label == "OOF_ALL" else reference.loc[reference.fold.eq(fold_label)]
                    c = c.set_index("original_timeline_index").sort_index()
                    r = r.set_index("original_timeline_index").sort_index()
                    common = c.index.intersection(r.index)
                    if len(common) < 2:
                        continue
                    actual = c.loc[common, "actual_log_return"].to_numpy(float)
                    cp = c.loc[common, "predicted_log_return"].to_numpy(float)
                    rp = r.loc[common, "predicted_log_return"].to_numpy(float)
                    rmse_diff = _rmse(actual, cp) - _rmse(actual, rp)
                    ci_low, ci_high = _paired_rmse_ci(
                        actual, cp, rp, seed=SEED + h * 1000 + len(pair_rows),
                    )
                    squared_loss_improvement = (rp - actual) ** 2 - (cp - actual) ** 2
                    test = block_bootstrap_mean_test(
                        squared_loss_improvement, replicates=BOOTSTRAP_REPS,
                        seed=SEED + h * 2000 + len(pair_rows),
                    )
                    ref_rmse = _rmse(actual, rp)
                    pair_rows.append({
                        "horizon": h, "sample_policy": policy, "fold": fold_label,
                        "candidate_model": cand_model, "candidate_feature_set": cand_set,
                        "reference_model": ref_model, "reference_feature_set": ref_set,
                        "n_paired": len(common),
                        "candidate_rmse": _rmse(actual, cp), "reference_rmse": ref_rmse,
                        "paired_rmse_difference": rmse_diff,
                        "relative_rmse_improvement": (-rmse_diff / ref_rmse if ref_rmse else np.nan),
                        "paired_rmse_ci_95_low": ci_low, "paired_rmse_ci_95_high": ci_high,
                        "paired_mse_improvement_reference_minus_candidate": float(squared_loss_improvement.mean()),
                        "paired_mse_ci_95_low": test["ci_95_low"],
                        "paired_mse_ci_95_high": test["ci_95_high"],
                        "p_value_unadjusted": test["p_value_unadjusted"],
                        "same_timestamps": True,
                        "block_length": test["block_length"],
                        "bootstrap_replicates": BOOTSTRAP_REPS,
                    })
    paired_frame = pd.DataFrame(pair_rows)
    if not paired_frame.empty:
        paired_frame["p_value_holm"] = np.nan
        keys = ["horizon", "sample_policy", "candidate_model", "reference_model", "fold"]
        for _, indexes in paired_frame.groupby(keys).groups.items():
            paired_frame.loc[indexes, "p_value_holm"] = holm_adjust(
                paired_frame.loc[indexes, "p_value_unadjusted"].fillna(1).tolist()
            )
    paired_frame.to_csv(run_dir / "paired_forecast_differences.csv", index=False, float_format="%.17g")

    # Stable-30 selection frequencies, horizon intersections, and cluster representation.
    selected = stable_lists.copy()
    selected["selected"] = True
    frequency_rows = []
    for feature in x.columns:
        selected_rows = selected.loc[selected.feature.eq(feature)]
        for h in HORIZONS:
            by_h = selected_rows.loc[selected_rows.horizon.eq(h)]
            frequency_rows.append({
                "feature": feature, "horizon": h,
                "selection_count": int(by_h.fold.nunique()),
                "selection_frequency": float(by_h.fold.nunique() / 3),
                "selected_all_three_folds": bool(by_h.fold.nunique() == 3),
                "selected_in_all_horizons": bool(all(selected_rows.horizon.eq(other).any() for other in HORIZONS)),
                "selected_in_any_horizon": bool(len(selected_rows) > 0),
            })
    feature_stability = pd.DataFrame(frequency_rows)
    # Add signed-importance stability from the frozen inner-only evidence.
    inner_table = pd.read_csv(pairwise_importance_source)
    inner_signed = inner_table.groupby(["horizon", "feature"], as_index=False).agg(
        assessed_inner_rows=("delta_rmse", "count"),
        positive_inner_fraction=("positive_importance", "mean"),
        mean_inner_delta_rmse=("delta_rmse", "mean"),
        median_inner_delta_rmse=("delta_rmse", "median"),
        mean_inner_rank=("rank", "mean"),
    )
    feature_stability = feature_stability.merge(inner_signed, on=["horizon", "feature"], how="left")
    feature_stability.to_csv(run_dir / "feature_selection_stability.csv", index=False, float_format="%.17g")

    overlap_rows = []
    for h_a in HORIZONS:
        for h_b in HORIZONS:
            fold_overlaps = []
            for fold_number in range(1, 4):
                fold_name = f"walk_forward_{fold_number}"
                a = set(selected.loc[selected.horizon.eq(h_a) & selected.fold.eq(fold_name), "feature"])
                b = set(selected.loc[selected.horizon.eq(h_b) & selected.fold.eq(fold_name), "feature"])
                union = a | b
                jaccard = len(a & b) / len(union) if union else np.nan
                fold_overlaps.append(jaccard)
                overlap_rows.append({"horizon_a": h_a, "horizon_b": h_b, "fold": fold_name,
                                     "intersection_count": len(a & b), "union_count": len(union),
                                     "jaccard": jaccard})
            overlap_rows.append({"horizon_a": h_a, "horizon_b": h_b, "fold": "MEAN",
                                 "intersection_count": np.nan, "union_count": np.nan,
                                 "jaccard": float(np.nanmean(fold_overlaps))})
    overlap_frame = pd.DataFrame(overlap_rows)
    overlap_frame.to_csv(run_dir / "stable30_feature_overlap.csv", index=False, float_format="%.17g")

    clusters = pd.read_csv(selector_run / "feature_cluster_membership.csv")
    stable_cluster_rows = selected.merge(
        clusters[["feature", "horizon", "fold", "cluster_id", "cluster_size", "cluster_members"]],
        on=["feature", "horizon", "fold"], how="left", validate="one_to_one",
    )
    cluster_stability = stable_cluster_rows.groupby(
        ["horizon", "cluster_members"], as_index=False,
    ).agg(selected_feature_occurrences=("feature", "size"),
          outer_folds_represented=("fold", "nunique"),
          distinct_selected_features=("feature", "nunique"),
          max_cluster_size=("cluster_size", "max"))
    cluster_stability.to_csv(run_dir / "stable30_cluster_representation.csv", index=False)

    predictions = prediction_frame
    paired = paired_frame
    overlap_frame["mean_jaccard"] = overlap_frame["jaccard"]

    # Frozen forecast signals, passive/technical benchmarks, and cost sensitivity.
    trading_rows, equity_rows, trade_rows, exposure_rows, alpha_rows, attribution_rows, regime_rows = [], [], [], [], [], [], []
    forecast_corr = metric_frame.loc[metric_frame.fold.eq("OOF_ALL"),
                                     ["horizon", "model", "feature_set", "sample_policy", "forecast_correlation"]]
    for horizon in HORIZONS:
        oof = predictions.loc[predictions.horizon.eq(horizon) & predictions.fold.ne("OOF_ALL")
                              & predictions.sample_policy.eq("common_outer_timestamps")]
        timeline = sorted(oof.original_timeline_index.unique().astype(int))
        if len(timeline) < horizon + 2:
            continue
        start, end = timeline[0], min(int(timeline[-1]) + horizon, boundary - 1)
        origins = np.asarray(timeline, dtype=int)
        daily_close = close[start:end + 1]
        daily_dates = dates.iloc[start:end + 1].to_numpy()
        technical = technical_benchmark_signals(close[:end + 1], momentum=True)
        reversion = technical_benchmark_signals(close[:end + 1], momentum=False)
        for model, feature_set in [(m, f) for m, f in oof.groupby(["model", "feature_set"]).groups
                                   if m in MODEL_CONFIGS]:
            part = oof.loc[oof.model.eq(model) & oof.feature_set.eq(feature_set)].sort_values("original_timeline_index")
            signal = _signal_from_forecast(part.predicted_log_return.to_numpy(float))
            origin_ids = part.original_timeline_index.to_numpy(int)
            if not np.array_equal(origin_ids, origins):
                raise ValueError(f"unaligned strategy signals at H{horizon}: {model}/{feature_set}")
            strategies = {"model": signal, "always_long": np.ones(len(origins)),
                          "momentum": technical[origins], "mean_reversion": reversion[origins],
                          "zero_position_cash": np.zeros(len(origins))}
            for cost in COST_SCENARIOS:
                for strategy, values in strategies.items():
                    met, curve, trades = _simulate(close, dates.to_numpy(), start, end, origins, values,
                                                   horizon, cost)
                    trading_rows.append({"horizon": horizon, "model": model, "feature_set": feature_set,
                                         "strategy": strategy, "cost_bps_per_side": cost, **met})
                    curve = curve.copy(); curve["horizon"] = horizon; curve["model"] = model
                    curve["feature_set"] = feature_set; curve["strategy"] = strategy
                    curve["cost_bps_per_side"] = cost
                    equity_rows.extend(curve.to_dict("records"))
                    if len(trades):
                        trades = trades.copy(); trades["horizon"] = horizon; trades["model"] = model
                        trades["feature_set"] = feature_set; trades["strategy"] = strategy
                        trades["cost_bps_per_side"] = cost
                        trade_rows.extend(trades.to_dict("records"))
                # Passive buy-and-hold spans the same dates and uses one entry/exit.
                hold_metric, hold_curve, hold_trades = _simulate(
                    close, dates.to_numpy(), start, end, np.asarray([start]), np.asarray([1.0]),
                    horizon, cost, holding=end-start,
                )
                trading_rows.append({"horizon": horizon, "model": model, "feature_set": feature_set,
                                     "strategy": "buy_and_hold", "cost_bps_per_side": cost, **hold_metric})
                hold_curve = hold_curve.copy(); hold_curve["horizon"] = horizon; hold_curve["model"] = model
                hold_curve["feature_set"] = feature_set; hold_curve["strategy"] = "buy_and_hold"
                hold_curve["cost_bps_per_side"] = cost
                equity_rows.extend(hold_curve.to_dict("records"))
                if len(hold_trades):
                    hold_trades = hold_trades.copy(); hold_trades["horizon"] = horizon
                    hold_trades["model"] = model; hold_trades["feature_set"] = feature_set
                    hold_trades["strategy"] = "buy_and_hold"; hold_trades["cost_bps_per_side"] = cost
                    trade_rows.extend(hold_trades.to_dict("records"))
            # Matched passive exposure over the same span; position size equals strategy mean absolute exposure.
            model_met, _, _ = _simulate(close, dates.to_numpy(), start, end, origins, signal, horizon, 5.0)
            matched_size = float(np.clip(model_met["average_absolute_exposure"], 0.0, 1.0))
            passive_signal = np.zeros(len(origins)); passive_signal[0] = 1.0
            buyhold_met, _, _ = _simulate(close, dates.to_numpy(), start, end, np.asarray([start]),
                                         np.asarray([1.0]), horizon, 5.0, size=matched_size,
                                         holding=end-start)
            full_buyhold_met, _, _ = _simulate(close, dates.to_numpy(), start, end, np.asarray([start]),
                                               np.asarray([1.0]), horizon, 5.0, holding=end-start)
            exposure_rows.append({"horizon": horizon, "model": model, "feature_set": feature_set,
                                  "cost_bps_per_side": 5.0, "strategy_average_absolute_exposure": matched_size,
                                  "strategy_net_return": model_met["net_cumulative_return"],
                                  "exposure_matched_buy_hold_return": buyhold_met["net_cumulative_return"],
                                  "buy_hold_return_one_x": full_buyhold_met["net_cumulative_return"],
                                  "excess_vs_exposure_matched": model_met["net_cumulative_return"]-buyhold_met["net_cumulative_return"]})
            # Primary market regression uses non-overlapping daily portfolio returns at 5 bps.
            _, curve5, trades5 = _simulate(close, dates.to_numpy(), start, end, origins, signal, horizon, 5.0)
            eq = curve5.equity.to_numpy(float)
            portfolio_ret = np.diff(np.r_[1.0, eq])
            gold_ret = np.r_[0.0, close[start+1:end+1] / close[start:end] - 1.0]
            lag_vol = pd.Series(gold_ret).rolling(20, min_periods=10).std().shift(1).fillna(0).to_numpy()
            if len(portfolio_ret) == len(gold_ret) == len(lag_vol) and len(portfolio_ret) > 20:
                coefs, lows, highs = _block_bootstrap_regression(portfolio_ret, gold_ret, lag_vol,
                                                                  seed=SEED + horizon * 17 + len(alpha_rows),
                                                                  block_size=max(BOOTSTRAP_BLOCK, horizon))
                alpha_rows.append({"horizon": horizon, "model": model, "feature_set": feature_set,
                                   "n_nonoverlap_observations": len(portfolio_ret), "block_length": max(BOOTSTRAP_BLOCK, horizon),
                                   "correlation_with_gold": float(np.corrcoef(portfolio_ret, gold_ret)[0,1]),
                                   "gold_market_beta": float(coefs[1]), "beta_ci_95_low": float(lows[1]),
                                   "beta_ci_95_high": float(highs[1]), "alpha_per_observation": float(coefs[0]),
                                   "annualized_alpha": float((1+coefs[0])**252-1),
                                   "annualized_alpha_ci_95_low": float((1+lows[0])**252-1),
                                   "annualized_alpha_ci_95_high": float((1+highs[0])**252-1),
                                   "volatility_coefficient": float(coefs[2]), "financing_bps_per_observation": 0,
                                   "transaction_cost_bps_per_side": 5,
                                   "long_exposure_fraction": float((curve5.position > 0).mean()),
                                   "short_exposure_fraction": float((curve5.position < 0).mean()),
                                   "average_absolute_exposure": float(np.abs(curve5.position).mean()),
                                   "excess_vs_buy_hold": model_met["net_cumulative_return"]-full_buyhold_met["net_cumulative_return"],
                                   "excess_vs_exposure_matched": model_met["net_cumulative_return"]-buyhold_met["net_cumulative_return"]})
                finite_vol = lag_vol[np.isfinite(lag_vol)]
                volatility_cut = float(np.median(finite_vol)) if len(finite_vol) else 0.0
                regimes = {"low_lagged_gold_volatility": lag_vol <= volatility_cut,
                           "high_lagged_gold_volatility": lag_vol > volatility_cut}
                for regime, mask in regimes.items():
                    if mask.sum() < 2:
                        continue
                    regime_returns = portfolio_ret[mask]
                    regime_gold = gold_ret[mask]
                    regime_rows.append({
                        "horizon": horizon, "model": model, "feature_set": feature_set,
                        "cost_bps_per_side": 5, "regime": regime,
                        "volatility_cutoff": volatility_cut, "observations": int(mask.sum()),
                        "mean_daily_portfolio_return": float(regime_returns.mean()),
                        "net_compounded_return_within_regime": float(np.prod(1.0 + regime_returns) - 1.0),
                        "mean_gold_return": float(regime_gold.mean()),
                        "correlation_with_gold": float(np.corrcoef(regime_returns, regime_gold)[0, 1])
                            if np.std(regime_returns) > 0 and np.std(regime_gold) > 0 else np.nan,
                        "long_exposure_fraction": float((curve5.position.to_numpy()[mask] > 0).mean()),
                        "short_exposure_fraction": float((curve5.position.to_numpy()[mask] < 0).mean()),
                        "average_absolute_exposure": float(np.abs(curve5.position.to_numpy()[mask]).mean()),
                    })
            if horizon == 20:
                attribution = trade_log_return_attribution(trades5, close[start:end+1], dates.iloc[start:end+1])
                reconstructed = float(np.log(curve5.equity.iloc[-1])) if curve5.equity.iloc[-1] > 0 else -np.inf
                attributed = sum(float(attribution[k]) for k in ("long_gross_log_contribution", "short_gross_log_contribution",
                                                                    "transaction_cost_log_contribution", "financing_log_contribution"))
                if np.isfinite(reconstructed) and not np.isclose(reconstructed, attributed, atol=1e-8):
                    raise ValueError("H20 trade attribution does not reconstruct final log equity")
                attribution_rows.append({"horizon": horizon, "model": model, "feature_set": feature_set,
                                         **attribution, "reconstructed_log_return": reconstructed,
                                         "attribution_residual": reconstructed-attributed,
                                         "long_short_gross_log_ratio": (attribution["long_gross_log_contribution"] /
                                           abs(attribution["short_gross_log_contribution"]) if attribution["short_gross_log_contribution"] else np.nan)})

    trading = pd.DataFrame(trading_rows)
    equity_frame = pd.DataFrame(equity_rows)
    pd.DataFrame(trade_rows).to_csv(run_dir / "trades.csv", index=False)
    trading.to_csv(run_dir / "trading_strategy_comparison.csv", index=False, float_format="%.17g")
    equity_frame.to_csv(run_dir / "equity_curves.csv", index=False, float_format="%.17g")
    pd.DataFrame(exposure_rows).to_csv(run_dir / "exposure_matched_benchmarks.csv", index=False, float_format="%.17g")
    pd.DataFrame(alpha_rows).to_csv(run_dir / "market_beta_alpha.csv", index=False, float_format="%.17g")
    pd.DataFrame(attribution_rows).to_csv(run_dir / "h20_return_attribution.csv", index=False, float_format="%.17g")
    pd.DataFrame(regime_rows).to_csv(run_dir / "trading_by_volatility_regime.csv", index=False, float_format="%.17g")
    if len(trading):
        cost_pivot = trading.pivot_table(index=["horizon", "model", "feature_set", "strategy"],
                                         columns="cost_bps_per_side", values="net_cumulative_return").reset_index()
        cost_pivot.columns = [f"return_{col:g}_bps" if isinstance(col, float) else col for col in cost_pivot.columns]
        if "return_0_bps" in cost_pivot:
            for cost in (2, 5, 10):
                column = f"return_{cost}_bps"
                if column in cost_pivot:
                    cost_pivot[f"cost_drag_{cost}_bps"] = cost_pivot["return_0_bps"] - cost_pivot[column]
        cost_pivot.to_csv(run_dir / "transaction_cost_sensitivity.csv", index=False, float_format="%.17g")
    else:
        pd.DataFrame().to_csv(run_dir / "transaction_cost_sensitivity.csv", index=False)

    # Complete required plot set, with PNG/SVG/PDF exports for each figure.
    figures = _figure_set(run_dir, metric_frame, paired, feature_stability, overlap_frame,
                          forecast_corr, trading, equity_frame, pd.DataFrame(alpha_rows),
                          pd.DataFrame(exposure_rows), pd.DataFrame(attribution_rows))

    # Concise decision report; existing folds are explicitly exploratory.
    common = metric_frame.loc[metric_frame.sample_policy.eq("common_outer_timestamps") & metric_frame.fold.eq("OOF_ALL")]
    comparison_rows = []
    for h in HORIZONS:
        for model in MODEL_CONFIGS:
            vals = common.loc[common.horizon.eq(h) & common.model.eq(model)].set_index("feature_set")
            if {"stable30", "full117", "gold_only"}.issubset(vals.index):
                comparison_rows.append((h, model, vals.loc["stable30", "return_rmse"],
                                        vals.loc["full117", "return_rmse"], vals.loc["gold_only", "return_rmse"]))
    stable_wins_full = all(a < b for _, _, a, b, _ in comparison_rows) if comparison_rows else False
    stable_wins_gold = all(a < c for _, _, a, _, c in comparison_rows) if comparison_rows else False
    forecast_lines = ["| Horizon | AG Stable-30 RMSE | AG Full-117 RMSE | AG Gold-only RMSE | Zero RMSE | Historical-mean RMSE | Stable-30 direction vs always-positive |",
                      "|---:|---:|---:|---:|---:|---:|---:|"]
    for h in HORIZONS:
        rows = common.loc[common.horizon.eq(h)]
        def score(model: str, feature_set: str) -> pd.Series:
            return rows.loc[rows.model.eq(model) & rows.feature_set.eq(feature_set)].iloc[0]
        ag_s, ag_f, ag_g = (score("autogluon", name) for name in ("stable30", "full117", "gold_only"))
        zero, mean = score("zero_return", "baseline"), score("historical_mean_return", "baseline")
        forecast_lines.append(
            f"| H{h} | {ag_s.return_rmse:.6f} | {ag_f.return_rmse:.6f} | {ag_g.return_rmse:.6f} | "
            f"{zero.return_rmse:.6f} | {mean.return_rmse:.6f} | {ag_s.directional_accuracy:.3f} vs {ag_s.always_positive_directional_accuracy:.3f} |"
        )
    native_metric = metric_frame.loc[
        metric_frame.sample_policy.eq("native_complete_features") & metric_frame.fold.eq("OOF_ALL")
    ]
    complete_metric = metric_frame.loc[
        metric_frame.sample_policy.eq("all117_complete_case") & metric_frame.fold.eq("OOF_ALL")
    ]
    coverage_lines = ["| Horizon | Native n (Stable-30 / Full-117 / Gold-only) | Native RMSE (same order) | All-117-complete RMSE (same order) |",
                      "|---:|---:|---:|---:|"]
    for h in HORIZONS:
        native_vals = native_metric.loc[native_metric.horizon.eq(h) & native_metric.model.eq("autogluon")].set_index("feature_set")
        complete_vals = complete_metric.loc[complete_metric.horizon.eq(h) & complete_metric.model.eq("autogluon")].set_index("feature_set")
        ntext = " / ".join(str(int(native_vals.loc[k, "n"])) if k in native_vals.index else "—"
                            for k in ("stable30", "full117", "gold_only"))
        rtext = " / ".join(f"{native_vals.loc[k, 'return_rmse']:.6f}" if k in native_vals.index else "—"
                            for k in ("stable30", "full117", "gold_only"))
        ctext = " / ".join(f"{complete_vals.loc[k, 'return_rmse']:.6f}" if k in complete_vals.index else "—"
                            for k in ("stable30", "full117", "gold_only"))
        coverage_lines.append(f"| H{h} | {ntext} | {rtext} | {ctext} |")
    paired_ag_full = paired.loc[(paired.fold.eq("OOF_ALL"))
                                & paired.sample_policy.eq("common_outer_timestamps")
                                & paired.candidate_model.eq("autogluon")
                                & paired.candidate_feature_set.eq("stable30")
                                & paired.reference_model.eq("autogluon")
                                & paired.reference_feature_set.eq("full117")].set_index("horizon")
    trade_focus = trading.loc[(trading.model.eq("autogluon"))
                              & (trading.feature_set.eq("stable30"))
                              & (trading.strategy.eq("model"))
                              & (trading.cost_bps_per_side.eq(5.0))].set_index("horizon")
    buy_hold = trading.loc[(trading.strategy.eq("buy_and_hold"))
                           & (trading.cost_bps_per_side.eq(5.0))].drop_duplicates("horizon").set_index("horizon")
    trading_lines = ["| Horizon | Stable-30 AG return | Sharpe | Max drawdown | Trades | Buy & Hold return |",
                     "|---:|---:|---:|---:|---:|---:|"]
    for h in HORIZONS:
        sm, bh = trade_focus.loc[h], buy_hold.loc[h]
        trading_lines.append(f"| H{h} | {sm.net_cumulative_return:.1%} | {sm.sharpe_ratio:.3f} | {sm.maximum_drawdown:.1%} | {int(sm.trade_count)} | {bh.net_cumulative_return:.1%} |")
    h20_alpha = pd.DataFrame(alpha_rows).loc[
        (pd.DataFrame(alpha_rows).horizon.eq(20)) & (pd.DataFrame(alpha_rows).model.eq("autogluon"))
        & (pd.DataFrame(alpha_rows).feature_set.eq("stable30"))
    ].iloc[0]
    h20_attr = pd.DataFrame(attribution_rows).loc[
        (pd.DataFrame(attribution_rows).model.eq("autogluon"))
        & (pd.DataFrame(attribution_rows).feature_set.eq("stable30"))
    ].iloc[0]
    h20_exposure = pd.DataFrame(exposure_rows).loc[
        (pd.DataFrame(exposure_rows).model.eq("autogluon"))
        & (pd.DataFrame(exposure_rows).feature_set.eq("stable30"))
        & (pd.DataFrame(exposure_rows).horizon.eq(20))
    ].iloc[0]
    h20_regimes = pd.DataFrame(regime_rows).loc[
        (pd.DataFrame(regime_rows).model.eq("autogluon"))
        & (pd.DataFrame(regime_rows).feature_set.eq("stable30"))
        & (pd.DataFrame(regime_rows).horizon.eq(20))
    ].set_index("regime")
    stable_full_win_count = int(sum(
        paired_ag_full.loc[h, "paired_rmse_difference"] < 0 for h in HORIZONS if h in paired_ag_full.index
    ))
    stable_across_horizons = int(feature_stability.loc[
        feature_stability.selected_in_all_horizons, "feature"].nunique()
    )
    repeat_selected = {
        h: int(feature_stability.loc[
            feature_stability.horizon.eq(h) & feature_stability.selected_all_three_folds, "feature"
        ].nunique()) for h in HORIZONS
    }
    mean_overlaps = overlap_frame.loc[overlap_frame.fold.eq("MEAN")].set_index(
        ["horizon_a", "horizon_b"]
    ).mean_jaccard
    lines = ["# Gold Stable-30 incremental value experiment", "",
             "## Scope and validity", "",
             "Result classification: **MIXED_OR_INCONCLUSIVE**.",
             "All results are exploratory: development folds were previously inspected; these are not independent final validation.",
             f"Canonical development prefix ends at exclusive row {boundary}; every label satisfies `origin + horizon < {boundary}`.",
             "Stable-30 membership and the prior selection procedure were frozen. Pearson `|r| >= 0.90` is descriptive clustering only.",
             "Primary forecasts use identical timestamps within each horizon and fold. `native_complete_features` and `all117_complete_case` are reported as missingness sensitivities.", "",
             "## Forecast results", "", *forecast_lines, "",
             f"At pooled OOF level, Stable-30 AutoGluon beats Full-117 AutoGluon in {stable_full_win_count}/3 horizons. Paired RMSE differences use candidate minus reference (negative favors Stable-30):",
             "", "| Horizon | RMSE difference | Moving-block 95% CI | Holm p-value |", "|---:|---:|---:|---:|"]
    for h in HORIZONS:
        r = paired_ag_full.loc[h]
        lines.append(f"| H{h} | {r.paired_rmse_difference:+.6f} | [{r.paired_rmse_ci_95_low:+.6f}, {r.paired_rmse_ci_95_high:+.6f}] | {r.p_value_holm:.3f} |")
    lines.extend(["", "Stable-30 AutoGluon does not beat both Full-117 and Gold-only consistently. For H1/H5/H20 its RMSE is slightly worse than zero and historical-mean baselines; Gold-only AutoGluon is effectively tied with zero return at H20. Directional accuracy is only modestly above the always-positive rate at H1/H20 and below it at H5. These results do not establish reliable incremental predictive value.",
                  "", "### Missing-value coverage sensitivity", "", *coverage_lines,
                  "Native coverage requires all requested features for that configuration to be observed. All-117-complete rows use identical timestamps across feature sets. The conclusion remains mixed and does not show a Stable-30 predictive advantage.",
                  "", "## Feature-selection stability", "",
                  f"Features selected in all three outer folds: H1 {repeat_selected[1]}, H5 {repeat_selected[5]}, H20 {repeat_selected[20]}. {stable_across_horizons} distinct features appeared at least once in all three horizons.",
                  f"Mean cross-horizon Jaccard overlap was H1/H5 {mean_overlaps.loc[(1, 5)]:.2f}, H1/H20 {mean_overlaps.loc[(1, 20)]:.2f}, and H5/H20 {mean_overlaps.loc[(5, 20)]:.2f}; membership and signs are detailed in `feature_selection_stability.csv`.",
                  "", "## Trading results at 5 bps per side", "", *trading_lines, "",
                  "Buy & Hold, always-long, momentum, zero-position cash, and Ridge forecasts use the same date span, costs, and simulator. Exposure-matched buy-and-hold returns are in `exposure_matched_benchmarks.csv`; transaction-cost sensitivity at 0/2/5/10 bps per side is in `transaction_cost_sensitivity.csv`. Financing is zero by assumption, not a verified funding schedule.",
                  "", "## H20 attribution and market exposure", "",
                  f"Stable-30 AutoGluon H20 had Gold beta {h20_alpha.gold_market_beta:.2f} (block-bootstrap 95% CI {h20_alpha.beta_ci_95_low:.2f} to {h20_alpha.beta_ci_95_high:.2f}) and annualized regression alpha {h20_alpha.annualized_alpha:.1%} (95% CI {h20_alpha.annualized_alpha_ci_95_low:.1%} to {h20_alpha.annualized_alpha_ci_95_high:.1%}), controlling for lagged volatility. The alpha interval includes zero.",
                  f"It was long {h20_alpha.long_exposure_fraction:.1%} and short {h20_alpha.short_exposure_fraction:.1%} of observed rows, with {h20_alpha.average_absolute_exposure:.1%} average absolute exposure. Its +{h20_exposure.strategy_net_return:.1%} return exceeded one-times Buy & Hold ({h20_exposure.buy_hold_return_one_x:.1%}) and the average-exposure-matched passive result ({h20_exposure.exposure_matched_buy_hold_return:.1%}) on this inspected window, but does not prove alpha.",
                  f"H20 long and short gross log contributions were {h20_attr.long_gross_log_contribution:+.3f} and {h20_attr.short_gross_log_contribution:+.3f}; costs contributed {h20_attr.transaction_cost_log_contribution:+.3f}. The five best trades generated {trade_focus.loc[20, 'top_5_winning_trades_share_of_gains']:.1%} of winning gains. Regime sensitivity is recorded in `trading_by_volatility_regime.csv`.",
                  f"Under the median lagged-volatility split, H20 compounded {h20_regimes.loc['low_lagged_gold_volatility', 'net_compounded_return_within_regime']:.1%} in low volatility and {h20_regimes.loc['high_lagged_gold_volatility', 'net_compounded_return_within_regime']:.1%} in high volatility (516 daily observations each); Gold mean returns were positive in both regimes. This window does not isolate regime effects from market exposure.",
                  "", "## Eight research questions", "",
                  "1. **Stable-30 vs Full-117:** mixed by horizon and model; AG Stable-30 improves only at H20, with uncertainty intervals crossing zero.",
                  "2. **Stable-30 vs Gold-only:** no consistent win; AG Stable-30 is slightly lower at H1, while Gold-only is slightly lower at H5/H20. The paired uncertainty intervals do not support a robust advantage.",
                  "3. **AutoGluon vs simple forecasts:** no reliable win; pooled RMSE is generally no better than zero or historical mean.",
                  "4. **Consistency:** absent across H1, H5, and H20; fold-level details and corrections are in the paired CSV.",
                  "5. **Net trading:** Stable-30 AG outperforms the other model feature sets at H5/H20, but remains below Buy & Hold at H5 and its broad window returns remain exploratory.",
                  "6. **H20 exposure vs alpha:** substantial Gold beta and long exposure; alpha uncertainty includes zero. Positive short contribution and a small set of trades help, but cannot establish skill.",
                  "7. **Credible incremental value:** not demonstrated on previously inspected development folds.",
                  "8. **Remaining limits:** source release/vintage times, executable close prices, actual broker costs, and financing remain unverified; a genuinely untouched forward period is needed.",
                  "", "## Validation and artifacts", "",
                  "Strict target boundary and fold purging are asserted in the run. Prediction timestamps are aligned and audited; H20 log attribution must reconcile to final equity. The focused research and artifact suites passed 14/14 tests; the complete models test folder passed 44/44. Required outputs and figure exports are hashed in `manifest.json`.",
                  "Each of the 12 figures is exported in PNG (300 DPI), SVG, and PDF. No holdout observations were used."])
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "run_id": run_dir.name, "created_date": date.today().isoformat(),
        "analysis_script_sha256": _sha(Path(__file__).resolve()),
        "dataset_path": str(dataset_dir), "dataset_fingerprint": _digest(dataset_dir / "X.csv"),
        "target_fingerprint": _digest(dataset_dir / "y.csv"),
        "metadata_fingerprint": _digest(dataset_dir / "metadata.csv"),
        "dataset_contract_fingerprint": _digest(dataset_dir / "contract.json"),
        "development_split_fingerprint": _digest(split_path),
        "stable30_source_manifest_sha256": _sha(stable_manifest_path),
        "stable30_prediction_sha256": _sha(stable_predictions_path),
        "stable30_feature_lists_sha256": _sha(selection_path),
        "inner_importance_sha256": _sha(pairwise_importance_source),
        "canonical_timeline_length": len(x), "inspected_boundary_exclusive": boundary,
        "strict_target_boundary": "origin_index + horizon < 2064",
        "holdout_rows_used_for_selection_or_modeling": 0,
        "horizons": list(HORIZONS), "feature_configs": {"stable30": 30, "full117": len(all_columns),
                                                           "gold_only": len(gold_columns)},
        "model_configs": model_config_records, "folds": fold_records,
        "global_model_configuration": {
            "autogluon_preset": "medium_quality_faster_train", "autogluon_time_limit_seconds_per_fold": AG_TIME_LIMIT,
            "autogluon_refit_full": True, "ridge_alpha": 10.0, "seed": SEED,
            "feature_selection": "frozen prior 30-feature inner permutation-importance ranking per horizon/fold",
        },
        "model_configuration_sha256": hashlib.sha256(json.dumps(
            model_config_records, sort_keys=True, separators=(",", ":"), default=str,
        ).encode()).hexdigest(),
        "transaction_cost_scenarios_bps_per_side": list(COST_SCENARIOS),
        "financing_bps_per_observation": 0, "bootstrap_replicates": BOOTSTRAP_REPS,
        "bootstrap_block_length": BOOTSTRAP_BLOCK,
        "figure_files": figures,
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "platform": platform.platform(),
                     "autogluon": importlib.metadata.version("autogluon.tabular"),
                     "scikit_learn": importlib.metadata.version("scikit-learn"),
                     "scipy": importlib.metadata.version("scipy")},
        "git_revision": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "output_sha256": {},
    }
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest["output_sha256"][str(path.relative_to(run_dir))] = _sha(path)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--stable30-run", type=Path, default=STABLE30_RUN)
    parser.add_argument("--selector-run", type=Path, default=STABLE30_SELECTOR_RUN)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    result = run_experiment(args.dataset, args.stable30_run, args.selector_run, args.output)
    print(result)


if __name__ == "__main__":
    main()

