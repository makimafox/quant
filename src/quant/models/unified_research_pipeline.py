"""Nested walk-forward Gold forecasting experiments.

This runner does not fetch data. It composes the repository's dataset, target, model,
calibration, metric, and trading components. Existing feature sets and fold
rules are frozen in the emitted experiment configuration.
"""

from __future__ import annotations

from quant.models.benchmark_metadata import native_benchmark_metadata

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quant.eda.datasets import load_dataset
from quant.features.gold import GOLD_CORE_FEATURES
from quant.models.backtest import (
    BacktestConfig,
    simulate_strategy,
    technical_benchmark_signals,
    trade_log_return_attribution,
)
from quant.models.feature_importance import _feature_sets, _inner_selection
from quant.models.kernel_regression import GaussianNadarayaWatsonRegressor
from quant.models.metrics import block_bootstrap_mean_test, holm_adjust, trading_metrics
from quant.models.research_pipeline import _fit_predict
from quant.models.signals import forecast_to_signal
from quant.models.target_research import (
    apply_calibrator,
    apply_volatility_regimes,
    classification_forecast_metrics,
    classification_reliability,
    construct_gold_targets_sparse,
    fit_linear_calibrator,
    fit_shrinkage_calibrator,
    fit_variance_scaler,
    fit_volatility_regime_thresholds,
    invert_volatility_normalized_forecast,
    quantile_forecast_metrics,
    return_forecast_metrics,
    target_distribution_summary,
    volatility_baseline_forecasts_sparse,
    volatility_forecast_metrics,
)


BOUNDARY = 2064
DEFAULT_HORIZONS = (1, 5, 20)
QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.95)
FEATURE_SET_NAMES = ("gold_only", "full_117", "stable_30")
DEFAULT_CONFIG: dict[str, Any] = {
    "protocol_id": "gold_unified_nested_walk_forward_v1",
    "boundary_exclusive": BOUNDARY,
    "horizons": list(DEFAULT_HORIZONS),
    "outer_fold_count": 4,
    "outer_validation_start_fraction": 0.40,
    "inner_tuning_fraction": 0.20,
    "minimum_fit_rows": 100,
    "minimum_tuning_rows": 30,
    "feature_sets": list(FEATURE_SET_NAMES),
    "ridge_alpha": 10.0,
    "kernel_regression": {
        "class": "GaussianNadarayaWatsonRegressor",
        "bandwidth_candidates": [2.0, 4.0, 8.0, 12.0, 20.0, 32.0],
        "selection_metric": "inner_tuning_rmse",
        "distance": "standardized_euclidean",
        "kernel": "gaussian",
    },
    "logistic_c": 1.0,
    "quantile_model": {
        "class": "sklearn.ensemble.GradientBoostingRegressor",
        "loss": "quantile",
        "n_estimators": 100,
        "max_depth": 2,
        "learning_rate": 0.05,
        "random_state": 1729,
    },
    "volatility_window": 20,
    "volatility_ewma_decay": 0.94,
    "direction_probability_thresholds": {"short_below": 0.45, "long_at_or_above": 0.55},
    "transaction_cost_bps_per_side": 5.0,
    "financing_bps_per_observation": 0.0,
    "volatility_sizing": {"target_horizon_volatility": 0.01, "maximum_exposure": 1.0},
    "annualization_observations_per_year": 252,
    "bootstrap_replicates": 1000,
    "bootstrap_seed": 1729,
    "persistence_rolling_window": 20,
    "calibration_methods": ["linear", "shrinkage", "variance_scaling"],
    "preprocessing": "median imputation and scaling fitted on each training partition only",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _canonical_inputs(
    dataset_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    x_rows, target_h1, metadata, contract = load_dataset(
        dataset_path, mode="exploratory_unverified",
    )
    timeline_ref = contract.get("canonical_timeline")
    if not isinstance(timeline_ref, dict) or timeline_ref.get("path") != "canonical_timeline.csv":
        raise ValueError("dataset lacks canonical_timeline.csv; rebuild it with the updated Gold dataset builder")
    timeline_path = dataset_path / "canonical_timeline.csv"
    if (not timeline_path.is_file() or _sha256(timeline_path) != timeline_ref.get("sha256")
            or timeline_path.stat().st_size != timeline_ref.get("bytes")):
        raise ValueError("canonical Gold timeline failed its dataset contract hash")
    timeline = pd.read_csv(timeline_path)
    required_timeline = {"canonical_timeline_index", "observation_date", "gold_close"}
    if not required_timeline.issubset(timeline.columns):
        raise ValueError("canonical timeline is missing an index, date, or close column")
    indices = pd.to_numeric(timeline["canonical_timeline_index"], errors="coerce").to_numpy(float)
    closes = pd.to_numeric(timeline["gold_close"], errors="coerce").to_numpy(float)
    dates = pd.to_datetime(timeline["observation_date"], errors="coerce")
    if (not np.isfinite(indices).all() or not np.array_equal(indices, np.arange(len(timeline)))
            or not np.isfinite(closes).all() or (closes <= 0).any()
            or dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing):
        raise ValueError("canonical timeline must be complete, positive, unique, and chronological")
    if (len(x_rows) != len(metadata) or len(x_rows) != len(target_h1)
            or not {"canonical_timeline_index", "observation_date", "origin_gold_close"}.issubset(metadata.columns)):
        raise ValueError("feature rows lack the canonical timeline alignment contract")
    row_indices_float = pd.to_numeric(metadata.canonical_timeline_index, errors="coerce").to_numpy(float)
    if (not np.isfinite(row_indices_float).all()
            or not np.array_equal(row_indices_float, row_indices_float.astype(int))):
        raise ValueError("dataset row canonical indices must be finite integers")
    row_indices = row_indices_float.astype(int)
    if ((row_indices < 0).any() or (row_indices + 1 >= len(timeline)).any()
            or np.any(np.diff(row_indices) <= 0)):
        raise ValueError("dataset row canonical indices must be unique, increasing, and in timeline range")
    origin_close = pd.to_numeric(metadata.origin_gold_close, errors="coerce").to_numpy(float)
    if not np.allclose(origin_close, closes[row_indices], rtol=1e-12, atol=1e-10):
        raise ValueError("dataset origin prices do not align to the canonical timeline")
    if "target_gold_close" not in metadata or "target_horizon_observations" not in metadata:
        raise ValueError("dataset lacks its frozen forward-price target alignment fields")
    if not pd.to_numeric(metadata.target_horizon_observations, errors="coerce").eq(1).all():
        raise ValueError("the unified runner requires the existing one-observation target dataset")
    target_close = pd.to_numeric(metadata.target_gold_close, errors="coerce").to_numpy(float)
    if not np.allclose(target_close, closes[row_indices + 1], rtol=1e-12, atol=1e-10):
        raise ValueError("stored H1 target closes do not align to canonical observation indices")
    stored_target = pd.to_numeric(target_h1, errors="coerce").to_numpy(float)
    if not np.allclose(stored_target, np.log(target_close / origin_close), rtol=1e-10, atol=1e-12):
        raise ValueError("stored H1 returns do not match canonical target prices")
    metadata_dates = pd.to_datetime(metadata.observation_date, errors="coerce")
    if metadata_dates.isna().any() or not np.array_equal(
            metadata_dates.to_numpy(), dates.iloc[row_indices].to_numpy()):
        raise ValueError("dataset observation dates do not align to the canonical timeline")
    x_full = pd.DataFrame(np.nan, index=np.arange(len(timeline)), columns=x_rows.columns, dtype=float)
    x_full.iloc[row_indices] = x_rows.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan,
    ).to_numpy(float)
    target_full = np.full(len(timeline), np.nan, dtype=float)
    target_full[row_indices] = pd.to_numeric(target_h1, errors="coerce").to_numpy(float)
    return x_full, timeline, contract, row_indices, closes, target_full


def _outer_folds(
    eligible: np.ndarray,
    *,
    horizon: int,
    boundary: int = BOUNDARY,
    count: int = 4,
    first_validation_fraction: float = 0.40,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    eligible = np.asarray(eligible, dtype=int)
    if (eligible.ndim != 1 or not len(eligible) or np.any(np.diff(eligible) <= 0)
            or np.any(eligible + horizon >= boundary)):
        raise ValueError("outer fold candidates must be ordered and strictly before the development boundary")
    first_validation = max(300, int(boundary * first_validation_fraction))
    validation_rows = eligible[eligible >= first_validation]
    blocks = [block for block in np.array_split(validation_rows, count) if len(block)]
    folds = []
    for number, validation in enumerate(blocks, start=1):
        training = eligible[eligible + horizon < int(validation[0])]
        if len(training) < 200 or len(validation) < 30:
            continue
        folds.append((f"outer_{number}", training.copy(), validation.copy()))
    if len(folds) < 2:
        raise ValueError("insufficient eligible development rows for nested walk-forward folds")
    return folds


def _inner_partition(
    train_rows: np.ndarray,
    *,
    horizon: int,
    fraction: float = 0.20,
    minimum_tune: int = 30,
    minimum_fit: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.asarray(train_rows, dtype=int)
    count = max(minimum_tune, int(np.ceil(len(rows) * fraction)))
    if count >= len(rows):
        raise ValueError("outer training block is too short for a disjoint tuning block")
    tune = rows[-count:]
    first_tune = int(tune[0])
    fit = rows[rows + horizon < first_tune]
    purged = rows[(rows > fit[-1] if len(fit) else rows < first_tune) & (rows < first_tune)]
    if len(fit) < minimum_fit:
        raise ValueError("horizon purge leaves too few inner-fit rows")
    return fit, tune, purged


def _fit_ridge_predict(
    x: pd.DataFrame,
    y: np.ndarray,
    fit_rows: np.ndarray,
    tune_rows: np.ndarray,
    test_rows: np.ndarray,
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from quant.models.feature_importance import _fit_ridge

    started = time.perf_counter()
    fit_prediction, state = _fit_ridge(
        x.iloc[fit_rows], y[fit_rows], x.iloc[np.r_[tune_rows, test_rows]], alpha=alpha,
    )
    elapsed = time.perf_counter() - started
    return fit_prediction[:len(tune_rows)], fit_prediction[len(tune_rows):], {
        "model": "ridge", "alpha": alpha, "training_seconds": elapsed,
        "fit_rows": int(len(fit_rows)), "tuning_rows": int(len(tune_rows)),
        "feature_order": state.get("feature_order", []), "state": state,
    }


def _fit_kernel_predict(
    x: pd.DataFrame,
    y: np.ndarray,
    fit_rows: np.ndarray,
    tune_rows: np.ndarray,
    test_rows: np.ndarray,
    *,
    bandwidth_candidates: tuple[float, ...],
    model_path: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Select Gaussian-kernel bandwidth on inner tuning rows only."""
    started = time.perf_counter()
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    fit_x = imputer.fit_transform(x.iloc[fit_rows])
    tune_x = imputer.transform(x.iloc[tune_rows])
    test_x = imputer.transform(x.iloc[test_rows])
    if not bandwidth_candidates or any(not np.isfinite(b) or b <= 0 for b in bandwidth_candidates):
        raise ValueError("kernel bandwidth candidates must be finite and positive")
    selection: list[tuple[float, float, GaussianNadarayaWatsonRegressor, np.ndarray]] = []
    for bandwidth in bandwidth_candidates:
        estimator = GaussianNadarayaWatsonRegressor(bandwidth=float(bandwidth)).fit(
            fit_x, y[fit_rows],
        )
        tune_prediction = estimator.predict(tune_x)
        rmse = float(np.sqrt(np.mean(np.square(tune_prediction - y[tune_rows]))))
        selection.append((rmse, float(bandwidth), estimator, tune_prediction))
    rmse, bandwidth, estimator, tune_prediction = min(selection, key=lambda item: (item[0], item[1]))
    test_prediction = estimator.predict(test_x)
    from joblib import dump

    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump({"imputer": imputer, "estimator": estimator, "feature_order": list(x.columns)}, model_path)
    details = {
        "model": "gaussian_nadaraya_watson", "bandwidth": bandwidth,
        "bandwidth_candidates": list(map(float, bandwidth_candidates)),
        "inner_tuning_rmse_by_bandwidth": {str(b): score for score, b, _, _ in selection},
        "inner_tuning_rmse": rmse, "training_seconds": time.perf_counter() - started,
        "fit_rows": int(len(fit_rows)), "tuning_rows": int(len(tune_rows)),
        "feature_order": list(x.columns), "imputer_statistics": imputer.statistics_.tolist(),
        "model_artifact": model_path.name,
    }
    return tune_prediction, test_prediction, details


def _fit_autogluon_predict(
    x: pd.DataFrame,
    y: np.ndarray,
    fit_rows: np.ndarray,
    tune_rows: np.ndarray,
    test_rows: np.ndarray,
    *,
    output_dir: Path,
    time_limit: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    tune_pred, test_pred, details = _fit_predict(
        "autogluon", x, y, fit_rows, tune_rows, test_rows,
        model_dir=output_dir, time_limit=time_limit,
    )
    return tune_pred, test_pred, {
        **details, "training_seconds": time.perf_counter() - started,
        "fit_rows": int(len(fit_rows)), "tuning_rows": int(len(tune_rows)),
    }


def _fit_logistic_predict(
    x: pd.DataFrame,
    y: np.ndarray,
    fit_rows: np.ndarray,
    tune_rows: np.ndarray,
    test_rows: np.ndarray,
    *,
    c: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    labels = y[fit_rows].astype(int)
    prevalence = float(labels.mean())
    if len(np.unique(labels)) < 2:
        return (np.full(len(tune_rows), prevalence), np.full(len(test_rows), prevalence), {
            "model": "logistic_regression", "status": "ONE_CLASS_FIT_PREVALENCE_FALLBACK",
            "training_seconds": time.perf_counter() - started,
            "fit_rows": int(len(fit_rows)), "prevalence": prevalence,
        })
    estimator = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000, class_weight=None, random_state=1729),
    )
    estimator.fit(x.iloc[fit_rows], labels)
    tune_probability = estimator.predict_proba(x.iloc[tune_rows])[:, 1]
    test_probability = estimator.predict_proba(x.iloc[test_rows])[:, 1]
    return tune_probability, test_probability, {
        "model": "logistic_regression", "C": c,
        "training_seconds": time.perf_counter() - started,
        "fit_rows": int(len(fit_rows)), "tuning_rows": int(len(tune_rows)),
        "prevalence": prevalence,
    }


def _fit_quantiles(
    x: pd.DataFrame,
    y: np.ndarray,
    fit_rows: np.ndarray,
    tune_rows: np.ndarray,
    test_rows: np.ndarray,
) -> tuple[dict[float, np.ndarray], dict[float, np.ndarray], list[dict[str, Any]]]:
    tune_predictions: dict[float, np.ndarray] = {}
    test_predictions: dict[float, np.ndarray] = {}
    details = []
    for quantile in QUANTILES:
        started = time.perf_counter()
        estimator = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            GradientBoostingRegressor(
                loss="quantile", alpha=quantile, n_estimators=100,
                max_depth=2, learning_rate=0.05, random_state=1729,
            ),
        )
        estimator.fit(x.iloc[fit_rows], y[fit_rows])
        tune_predictions[quantile] = estimator.predict(x.iloc[tune_rows])
        test_predictions[quantile] = estimator.predict(x.iloc[test_rows])
        details.append({
            "model": "gradient_boosting_quantile", "quantile": quantile,
            "training_seconds": time.perf_counter() - started,
            "fit_rows": int(len(fit_rows)), "tuning_rows": int(len(tune_rows)),
            "n_estimators": 100, "max_depth": 2, "learning_rate": 0.05,
            "random_state": 1729,
        })
    return tune_predictions, test_predictions, details


def _calibrated_direction(
    tune_probability: np.ndarray,
    test_probability: np.ndarray,
    tune_actual: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    clipped = np.clip(tune_probability, 1e-6, 1 - 1e-6)
    if len(np.unique(tune_actual)) < 2:
        return np.clip(test_probability, 1e-6, 1 - 1e-6), {"method": "unavailable_one_class_tuning"}
    tune_logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = LogisticRegression(C=1.0, max_iter=2000, random_state=1729)
    model.fit(tune_logits, tune_actual.astype(int))
    test = np.clip(test_probability, 1e-6, 1 - 1e-6)
    test_logits = np.log(test / (1 - test)).reshape(-1, 1)
    return model.predict_proba(test_logits)[:, 1], {
        "method": "platt_logistic_on_inner_predictions",
        "calibration_rows": int(len(tune_actual)), "C": 1.0,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.17g")


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a compact report table without an optional tabulate dependency."""
    if frame.empty:
        return "No rows."
    columns = [str(column) for column in frame.columns]

    def cell(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    rows = [[cell(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _append_return_result(
    prediction_rows: list[dict[str, Any]], metric_rows: list[dict[str, Any]],
    fold_rows: list[dict[str, Any]], *, horizon: int, fold: str, model: str,
    feature_set: str, calibration: str, indices: np.ndarray, actual: np.ndarray,
    predicted: np.ndarray, dates: np.ndarray,
    target_formulation: str = "raw_return", historical_mean: float | None = None,
) -> None:
    metrics = return_forecast_metrics(actual, predicted, historical_mean_forecast=historical_mean)
    metric = {
        "horizon": horizon, "fold": fold, "task": "raw_return",
        "target_formulation": target_formulation, "model": model,
        "feature_set": feature_set, "calibration": calibration,
        **metrics,
        "forecast_correlation": metrics["forecast_correlation"],
        "dispersion_ratio": metrics["forecast_to_actual_dispersion_ratio"],
        "improvement_over_zero_rmse": (
            1 - metrics["rmse"] / metrics["zero_return_rmse"]
            if metrics["zero_return_rmse"] else np.nan
        ),
        "improvement_over_historical_mean_rmse": (
            1 - metrics["rmse"] / metrics["historical_mean_rmse"]
            if np.isfinite(metrics["historical_mean_rmse"]) and metrics["historical_mean_rmse"] else np.nan
        ),
    }
    metric_rows.append(metric)
    fold_rows.append(dict(metric))
    for idx, y, p in zip(indices, actual, predicted):
        prediction_rows.append({
            "horizon": horizon, "fold": fold, "feature_set": feature_set,
            "model": model, "task": "raw_return", "target_formulation": target_formulation,
            "calibration_method": calibration, "canonical_timeline_index": int(idx),
            "date": str(dates[int(idx)]), "actual": float(y), "predicted": float(p),
        })


def _save_figure(fig: plt.Figure, output: Path, date_prefix: str, name: str) -> list[str]:
    paths = []
    for extension in ("png", "svg", "pdf"):
        path = output / f"{date_prefix}_{name}.{extension}"
        fig.savefig(path, dpi=300 if extension == "png" else None, bbox_inches="tight")
        paths.append(path.name)
    plt.close(fig)
    return paths


def _build_figures(
    output: Path,
    prefix: str,
    targets: pd.DataFrame,
    predictions: pd.DataFrame,
    forecast_metrics: pd.DataFrame,
    classification_metrics: pd.DataFrame,
    volatility_metrics: pd.DataFrame,
    quantile_metrics: pd.DataFrame,
    backtest_metrics: pd.DataFrame,
    equity_curves: list[pd.DataFrame],
    regime_metrics: pd.DataFrame,
) -> list[str]:
    figure_files: list[str] = []

    def save(fig: plt.Figure, name: str) -> None:
        figure_files.extend(_save_figure(fig, output, prefix, name))

    # 1. Target distributions by horizon.
    fig, ax = plt.subplots(figsize=(9, 5))
    for h in sorted(targets.horizon.unique()):
        values = targets.loc[targets.horizon.eq(h) & targets.target_kind.eq("raw_log_return"), "value"].dropna()
        ax.hist(values, bins=50, density=True, histtype="step", linewidth=1.5, label=f"H{h}")
    ax.set(title="Raw Return Target Distribution by Horizon", xlabel="Log return", ylabel="Density")
    ax.legend()
    save(fig, "target_distribution_by_horizon")

    # 2. Target formulation comparison.
    formulation = targets.groupby(["horizon", "target_kind"], as_index=False).agg(
        target_std=("value", "std"), target_mean=("value", "mean"),
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    for kind, rows in formulation.groupby("target_kind"):
        ax.plot(rows.horizon, rows.target_std, marker="o", label=kind)
    ax.set(title="Target Formulation Dispersion", xlabel="Horizon", ylabel="Development target SD")
    ax.legend()
    save(fig, "target_formulation_comparison")

    # 3. Return RMSE by model.
    returns = forecast_metrics.loc[forecast_metrics.task.eq("raw_return")]
    fig, ax = plt.subplots(figsize=(10, 5))
    grouped = returns.groupby(["model", "feature_set"], as_index=False).rmse.mean()
    for label, rows in grouped.groupby("feature_set"):
        ax.plot(rows.model, rows.rmse, marker="o", label=label)
    ax.set(title="Return RMSE by Model", ylabel="RMSE", xlabel="Model")
    ax.legend()
    save(fig, "return_rmse_by_model")

    # 4. Forecast correlation.
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, rows in returns.groupby("feature_set"):
        mean_rows = rows.groupby("model", as_index=False).forecast_correlation.mean()
        ax.plot(mean_rows.model, mean_rows.forecast_correlation, marker="o", label=label)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set(title="Forecast Correlation by Model", ylabel="Pearson correlation", xlabel="Model")
    ax.legend()
    save(fig, "forecast_correlation")

    # 5. Prediction compression.
    fig, ax = plt.subplots(figsize=(9, 5))
    compression = returns.groupby(["model", "feature_set"], as_index=False).dispersion_ratio.mean()
    for label, rows in compression.groupby("feature_set"):
        ax.plot(rows.model, rows.dispersion_ratio, marker="o", label=label)
    ax.axhline(1, color="black", linewidth=0.7)
    ax.set(title="Forecast Dispersion Ratio", ylabel="Prediction SD / actual SD", xlabel="Model")
    ax.legend()
    save(fig, "prediction_compression")

    # 6. Calibration before and after.
    calibration = predictions.loc[
        predictions.task.eq("raw_return") & predictions.calibration_method.isin(["uncalibrated", "linear"])
    ]
    fig, ax = plt.subplots(figsize=(7, 6))
    for method, rows in calibration.groupby("calibration_method"):
        if len(rows) > 20:
            ax.scatter(rows.predicted, rows.actual, s=8, alpha=0.25, label=method)
    bounds = np.nanquantile(np.r_[calibration.actual.to_numpy(float), calibration.predicted.to_numpy(float)], [0.01, 0.99])
    ax.plot(bounds, bounds, color="black", linestyle="--")
    ax.set(title="Return Calibration Before and After", xlabel="Predicted return", ylabel="Actual return")
    ax.legend()
    save(fig, "calibration_before_after")

    # 7. Direction reliability.
    fig, ax = plt.subplots(figsize=(6, 6))
    direction = predictions.loc[predictions.task.eq("direction") & predictions.calibration_method.eq("platt")]
    bins = direction.groupby(pd.cut(direction.predicted, bins=np.linspace(0, 1, 11)), observed=False).agg(
        mean_probability=("predicted", "mean"), observed_rate=("actual", "mean"),
    ).dropna()
    ax.plot([0, 1], [0, 1], color="black", linestyle="--")
    ax.plot(bins.mean_probability, bins.observed_rate, marker="o")
    ax.set(title="Directional Probability Reliability", xlabel="Mean predicted probability", ylabel="Observed positive rate")
    save(fig, "direction_classification_reliability")

    # 8. Volatility model versus baselines.
    fig, ax = plt.subplots(figsize=(10, 5))
    vol = volatility_metrics.groupby("model", as_index=False).qlike.mean().sort_values("model")
    ax.bar(vol.model, vol.qlike)
    ax.set(title="Future Volatility Forecast Comparison", ylabel="QLIKE", xlabel="Model")
    ax.tick_params(axis="x", rotation=25)
    save(fig, "volatility_forecast_comparison")

    # 9. Quantile coverage.
    fig, ax = plt.subplots(figsize=(8, 5))
    if not quantile_metrics.empty:
        rows = quantile_metrics.groupby("quantile", as_index=False).pinball_loss.mean()
        ax.plot(rows["quantile"], rows["pinball_loss"], marker="o", label="Pinball loss")
        ax.set(title="Quantile Forecast Loss and Coverage", xlabel="Forecast quantile", ylabel="Mean pinball loss")
        ax.legend()
    save(fig, "quantile_forecast_coverage")

    # 10. Model comparison across walk-forward folds.
    fig, ax = plt.subplots(figsize=(10, 5))
    raw = forecast_metrics.loc[forecast_metrics.task.eq("raw_return")]
    for model, rows in raw.groupby("model"):
        ax.plot(rows.fold, rows.rmse, marker="o", label=model)
    ax.set(title="Return RMSE Across Walk-forward Folds", ylabel="RMSE", xlabel="Outer fold")
    ax.legend()
    save(fig, "model_comparison_walk_forward_folds")

    # 11. Trading equity curves.
    fig, ax = plt.subplots(figsize=(10, 5))
    for curve in equity_curves:
        if len(curve):
            ax.plot(curve.date, curve.equity, alpha=0.7, label=str(curve.strategy.iloc[0]))
    ax.set(title="Trading Equity Curves", ylabel="Equity (start=1)", xlabel="Observation date")
    ax.legend(fontsize=7, ncol=2)
    save(fig, "trading_equity_curves")

    # 12. Drawdown comparison.
    fig, ax = plt.subplots(figsize=(10, 4))
    for curve in equity_curves:
        if len(curve):
            equity = curve.equity.to_numpy(float)
            drawdown = equity / np.maximum.accumulate(equity) - 1
            ax.plot(curve.date, drawdown, alpha=0.7, label=str(curve.strategy.iloc[0]))
    ax.set(title="Trading Drawdown Comparison", ylabel="Drawdown", xlabel="Observation date")
    ax.legend(fontsize=7, ncol=2)
    save(fig, "drawdown_comparison")

    # 13. Return and risk comparison.
    fig, ax = plt.subplots(figsize=(8, 6))
    if not backtest_metrics.empty:
        ax.scatter(backtest_metrics.net_return, backtest_metrics.maximum_drawdown)
        for row in backtest_metrics.itertuples():
            ax.annotate(str(row.strategy), (row.net_return, row.maximum_drawdown), fontsize=6)
    ax.set(title="Trading Return and Risk", xlabel="Net return", ylabel="Maximum drawdown")
    save(fig, "return_and_risk_comparison")

    # 14. Return performance by training-defined volatility regime.
    fig, ax = plt.subplots(figsize=(9, 5))
    if not regime_metrics.empty:
        for model, rows in regime_metrics.groupby("model"):
            ax.plot(rows.regime, rows.rmse, marker="o", label=model)
    ax.set(title="Forecast RMSE by Market Regime", xlabel="Ex-ante volatility regime", ylabel="RMSE")
    ax.legend(fontsize=7)
    save(fig, "forecast_performance_by_market_regime")
    return figure_files


def run_unified_research(
    dataset_dir: str | Path,
    output_root: str | Path,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    feature_sets: tuple[str, ...] = FEATURE_SET_NAMES,
    include_autogluon: bool = True,
    autogluon_time_limit: int = 30,
    bootstrap_replicates: int = 1000,
    kernel_bandwidth_candidates: tuple[float, ...] = tuple(
        DEFAULT_CONFIG["kernel_regression"]["bandwidth_candidates"],
    ),
) -> dict[str, Any]:
    """Execute all available targets on nested folds for reviewed real data."""
    if (not horizons or any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in horizons) or len(set(horizons)) != len(horizons)
            or not feature_sets or any(name not in FEATURE_SET_NAMES for name in feature_sets)
            or len(set(feature_sets)) != len(feature_sets)
            or autogluon_time_limit < 1 or bootstrap_replicates < 100
            or not kernel_bandwidth_candidates
            or any(not np.isfinite(b) or b <= 0 for b in kernel_bandwidth_candidates)):
        raise ValueError("invalid horizons, feature sets, model time limit, or bootstrap count")
    dataset = Path(dataset_dir)
    x_full, timeline, contract, row_indices, close, stored_h1 = _canonical_inputs(dataset)
    boundary = BOUNDARY
    if len(close) <= boundary:
        raise ValueError("canonical Gold timeline does not extend through the frozen development boundary")
    target_frame = construct_gold_targets_sparse(close, horizons)
    volatility_baselines = {
        h: volatility_baseline_forecasts_sparse(close, h) for h in horizons
    }
    feature_columns = list(x_full.columns)
    if len(feature_columns) != 117:
        raise ValueError(f"expected the frozen 117-feature dataset, found {len(feature_columns)}")
    base_feature_sets = _feature_sets(feature_columns)
    base_feature_sets["full_117"] = feature_columns
    base_feature_sets["gold_only"] = [name for name in GOLD_CORE_FEATURES if name in feature_columns]
    if not base_feature_sets["gold_only"]:
        raise ValueError("the frozen Gold-only feature group is empty")

    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = output / stamp
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = output / f"{stamp}_{suffix:02d}"
    run_dir.mkdir(parents=True)
    (run_dir / "models").mkdir()

    target_rows: list[dict[str, Any]] = []
    for h in horizons:
        for kind in ("raw_log_return", "volatility_normalized_return", "direction", "future_realized_volatility"):
            values = target_frame[f"{kind}_h{h}"].to_numpy(float)
            allowed = (np.arange(len(values)) + h < boundary) & np.isfinite(values)
            for idx in np.flatnonzero(allowed):
                target_rows.append({"canonical_timeline_index": int(idx), "horizon": h,
                                    "target_kind": kind, "value": float(values[idx])})
    targets_long = pd.DataFrame(target_rows)
    targets_long.to_csv(run_dir / "targets_development.csv", index=False, float_format="%.17g")
    target_distribution = pd.DataFrame([
        {
            "horizon": h,
            **target_distribution_summary(
                targets_long.loc[
                    targets_long.horizon.eq(h) & targets_long.target_kind.eq(kind), "value",
                ],
                label=kind,
            ),
        }
        for h in horizons
        for kind in ("raw_log_return", "volatility_normalized_return", "direction",
                     "future_realized_volatility")
        if (targets_long.horizon.eq(h) & targets_long.target_kind.eq(kind)).sum() >= 3
    ])
    target_distribution.to_csv(run_dir / "target_comparison.csv", index=False, float_format="%.17g")

    forecast_rows: list[dict[str, Any]] = []
    forecast_metric_rows: list[dict[str, Any]] = []
    class_metric_rows: list[dict[str, Any]] = []
    volatility_metric_rows: list[dict[str, Any]] = []
    quantile_metric_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    walk_forward_rows: list[dict[str, Any]] = []
    model_records: list[dict[str, Any]] = []
    return_prediction_cache: dict[tuple[int, str, str, str, str], list[dict[str, Any]]] = {}
    regime_rows: list[dict[str, Any]] = []

    for horizon in horizons:
        raw = target_frame[f"raw_log_return_h{horizon}"].to_numpy(float)
        scale = target_frame[f"ex_ante_volatility_scale_h{horizon}"].to_numpy(float)
        normalized = target_frame[f"volatility_normalized_return_h{horizon}"].to_numpy(float)
        direction = target_frame[f"direction_h{horizon}"].to_numpy(float)
        future_vol = target_frame[f"future_realized_volatility_h{horizon}"].to_numpy(float)
        feature_present = x_full.notna().any(axis=1).to_numpy()
        eligible = np.flatnonzero((np.arange(len(x_full)) + horizon < boundary)
                                  & feature_present & np.isfinite(raw))
        folds = _outer_folds(eligible, horizon=horizon)
        for fold_name, outer_train, test_rows in folds:
            fit_rows, tune_rows, purged_rows = _inner_partition(outer_train, horizon=horizon)
            # Existing nested Stable-30 selection is performed once per horizon
            # and outer fold using inner folds drawn only from outer training.
            stable_features: list[str] = []
            selection_details: dict[str, Any] = {"status": "NOT_REQUESTED"}
            if "stable_30" in feature_sets:
                stable_features, _, inner_importance, _, _, selection_details = _inner_selection(
                    x_full, raw, outer_train, base_feature_sets, feature_columns,
                    horizon, boundary, seed=1729,
                )
                stable_features = stable_features[:30]
                if len(stable_features) < 5:
                    selection_details = {**selection_details, "status": "INSUFFICIENT_STABLE_FEATURES"}
                    stable_features = []
            selected_sets: dict[str, list[str]] = {}
            if "gold_only" in feature_sets:
                selected_sets["gold_only"] = base_feature_sets["gold_only"]
            if "full_117" in feature_sets:
                selected_sets["full_117"] = feature_columns
            if "stable_30" in feature_sets and stable_features:
                selected_sets["stable_30"] = stable_features
            selection_path = run_dir / f"stable30_{horizon}_{fold_name}.json"
            selection_path.write_text(json.dumps(selection_details, indent=2, sort_keys=True, default=str) + "\n",
                                      encoding="utf-8")
            tune_actual_raw = raw[tune_rows]
            test_actual_raw = raw[test_rows]
            train_mean_raw = float(raw[outer_train].mean())
            baseline_raw = {
                "zero_return": np.zeros(len(test_rows)),
                "historical_mean": np.full(len(test_rows), train_mean_raw),
            }
            for baseline_name, baseline_prediction in baseline_raw.items():
                _append_return_result(
                    forecast_rows, forecast_metric_rows, walk_forward_rows,
                    horizon=horizon, fold=fold_name, model=baseline_name,
                    feature_set="baseline", calibration="uncalibrated",
                    indices=test_rows, actual=test_actual_raw, predicted=baseline_prediction,
                    dates=timeline.observation_date.astype(str).to_numpy(),
                    historical_mean=train_mean_raw,
                )

            for feature_name, names in selected_sets.items():
                x = x_full.loc[:, names]
                for target_name, target_values, invert_scale in (
                    ("raw_return", raw, False),
                    ("normalized_return", normalized, True),
                ):
                    valid_train = outer_train[np.isfinite(target_values[outer_train])]
                    valid_test = test_rows[np.isfinite(target_values[test_rows])]
                    if len(valid_train) < 200 or len(valid_test) < 30:
                        continue
                    fit, tune, purged = _inner_partition(valid_train, horizon=horizon)
                    y = target_values
                    model_names = ["ridge", "kernel_regression"] + (["autogluon"] if include_autogluon else [])
                    for model_name in model_names:
                        model_dir = run_dir / "models" / f"{horizon}_{fold_name}_{feature_name}_{target_name}_{model_name}"
                        if model_name == "ridge":
                            tune_prediction, test_prediction, details = _fit_ridge_predict(
                                x, y, fit, tune, valid_test, alpha=10.0,
                            )
                            model_file = model_dir.with_suffix(".json")
                            model_file.write_text(json.dumps(details["state"], indent=2, sort_keys=True) + "\n",
                                                  encoding="utf-8")
                            details["model_artifact"] = model_file.name
                        elif model_name == "kernel_regression":
                            tune_prediction, test_prediction, details = _fit_kernel_predict(
                                x, y, fit, tune, valid_test,
                                bandwidth_candidates=kernel_bandwidth_candidates,
                                model_path=model_dir.with_suffix(".joblib"),
                            )
                        else:
                            tune_prediction, test_prediction, details = _fit_autogluon_predict(
                                x, y, fit, tune, valid_test,
                                output_dir=model_dir, time_limit=autogluon_time_limit,
                            )
                        model_records.append({"horizon": horizon, "fold": fold_name,
                                              "feature_set": feature_name, "task": target_name,
                                              **{k: v for k, v in details.items() if k != "state"}})
                        if invert_scale:
                            tune_raw = invert_volatility_normalized_forecast(tune_prediction, scale[tune])
                            test_raw = invert_volatility_normalized_forecast(test_prediction, scale[valid_test])
                            tune_actual = raw[tune]
                            test_actual = raw[valid_test]
                        else:
                            tune_raw, test_raw = tune_prediction, test_prediction
                            tune_actual, test_actual = raw[tune], raw[valid_test]
                        calibration_methods: list[tuple[str, np.ndarray, dict[str, Any]]] = [
                            ("uncalibrated", test_raw, {"method": "identity"}),
                        ]
                        for method_name, fitter in (
                            ("linear", fit_linear_calibrator),
                            ("shrinkage", fit_shrinkage_calibrator),
                            ("variance_scaling", fit_variance_scaler),
                        ):
                            try:
                                calibration = fitter(tune_actual, tune_raw)
                                calibration_methods.append((
                                    method_name, apply_calibrator(test_raw, calibration), calibration,
                                ))
                            except ValueError as exc:
                                calibration_rows.append({"horizon": horizon, "fold": fold_name,
                                                        "model": model_name, "feature_set": feature_name,
                                                        "task": target_name, "method": method_name,
                                                        "status": f"UNAVAILABLE:{exc}"})
                        for calibration_name, prediction, calibration in calibration_methods:
                            _append_return_result(
                                forecast_rows, forecast_metric_rows, walk_forward_rows,
                                horizon=horizon, fold=fold_name, model=model_name,
                                feature_set=feature_name, calibration=calibration_name,
                                indices=valid_test, actual=test_actual, predicted=prediction,
                                dates=timeline.observation_date.astype(str).to_numpy(),
                                target_formulation=target_name,
                                historical_mean=train_mean_raw,
                            )
                            metric = forecast_metric_rows[-1]
                            calibration_rows.append({"horizon": horizon, "fold": fold_name,
                                                    "model": model_name, "feature_set": feature_name,
                                                    "task": target_name, "method": calibration_name,
                                                    **{k: v for k, v in calibration.items()
                                                       if isinstance(v, (str, int, float))},
                                                    "rmse": metric["rmse"], "mae": metric["mae"],
                                                    "forecast_correlation": metric["forecast_correlation"],
                                                    "dispersion_ratio": metric["dispersion_ratio"],
                                                    "n": metric["n"]})
                            return_prediction_cache[(horizon, fold_name, feature_name, target_name,
                                                     f"{model_name}:{calibration_name}")] = [
                                {"canonical_timeline_index": int(idx), "predicted": float(pred),
                                 "actual": float(act), "date": str(date)}
                                for idx, pred, act, date in zip(valid_test, prediction, test_actual,
                                                               timeline.observation_date.astype(str).to_numpy()[valid_test])
                            ]

                # Direction model and probability baselines.
                dtrain = outer_train[np.isfinite(direction[outer_train])]
                dtest = test_rows[np.isfinite(direction[test_rows])]
                if len(dtrain) == len(outer_train) and len(dtest) == len(test_rows):
                    dfit, dtune, _ = _inner_partition(dtrain, horizon=horizon)
                    tune_prob, test_prob, details = _fit_logistic_predict(
                        x, direction, dfit, dtune, dtest, c=1.0,
                    )
                    calibrated_prob, calibration_detail = _calibrated_direction(
                        tune_prob, test_prob, direction[dtune].astype(int),
                    )
                    model_records.append({"horizon": horizon, "fold": fold_name,
                                          "feature_set": feature_name, "task": "direction",
                                          **details, "calibration": calibration_detail})
                    prevalence = float(direction[dtrain].mean())
                    for model_name, probabilities, calibration_name in (
                        ("logistic_regression", test_prob, "uncalibrated"),
                        ("logistic_regression", calibrated_prob, "platt"),
                        ("always_positive", np.ones(len(dtest)) * (1 - 1e-6), "baseline"),
                        ("historical_prevalence", np.ones(len(dtest)) * prevalence, "baseline"),
                    ):
                        actual = direction[dtest].astype(int)
                        metrics = classification_forecast_metrics(actual, probabilities)
                        class_metric_rows.append({"horizon": horizon, "fold": fold_name,
                                                  "feature_set": feature_name, "model": model_name,
                                                  "calibration": calibration_name, **metrics})
                        for idx, act, pred in zip(dtest, actual, probabilities):
                            forecast_rows.append({"horizon": horizon, "fold": fold_name,
                                                  "feature_set": feature_name, "model": model_name,
                                                  "task": "direction", "calibration_method": calibration_name,
                                                  "canonical_timeline_index": int(idx),
                                                  "date": str(timeline.observation_date.iloc[idx]),
                                                  "actual": float(act), "predicted": float(pred)})
                    reliability = classification_reliability(
                        direction[dtest].astype(int), calibrated_prob, bins=10,
                    )
                    for item in reliability.to_dict("records"):
                        calibration_rows.append({"horizon": horizon, "fold": fold_name,
                                                 "model": "logistic_regression", "feature_set": feature_name,
                                                 "task": "direction_reliability", "method": "platt", **item})

                # Future realized volatility and past-only baseline comparisons.
                vtrain = outer_train[np.isfinite(future_vol[outer_train])]
                vtest = test_rows[np.isfinite(future_vol[test_rows])]
                if len(vtrain) == len(outer_train) and len(vtest) == len(test_rows):
                    vfit, vtune, _ = _inner_partition(vtrain, horizon=horizon)
                    tune_vol, test_vol, details = _fit_ridge_predict(
                        x, future_vol, vfit, vtune, vtest, alpha=10.0,
                    )
                    model_records.append({"horizon": horizon, "fold": fold_name,
                                          "feature_set": feature_name, "task": "volatility",
                                          **{k: v for k, v in details.items() if k != "state"}})
                    vol_methods: dict[str, np.ndarray] = {"ridge": np.maximum(test_vol, 0.0)}
                    for name in ("persistence_volatility_forecast", "rolling_volatility_forecast",
                                 "ewma_volatility_forecast"):
                        vol_methods[name] = volatility_baselines[horizon][name].to_numpy(float)[vtest]
                    for model_name, pred in vol_methods.items():
                        mask = np.isfinite(pred) & np.isfinite(future_vol[vtest])
                        if not mask.any():
                            continue
                        actual = future_vol[vtest][mask]
                        predicted = pred[mask]
                        metrics = volatility_forecast_metrics(actual, predicted)
                        volatility_metric_rows.append({"horizon": horizon, "fold": fold_name,
                                                       "feature_set": feature_name, "model": model_name,
                                                       **metrics})
                        for idx, act, estimate in zip(vtest[mask], actual, predicted):
                            forecast_rows.append({"horizon": horizon, "fold": fold_name,
                                                  "feature_set": feature_name, "model": model_name,
                                                  "task": "volatility", "calibration_method": "uncalibrated",
                                                  "canonical_timeline_index": int(idx),
                                                  "date": str(timeline.observation_date.iloc[idx]),
                                                  "actual": float(act), "predicted": float(estimate)})

                # Raw-return conditional quantiles. Additive residual calibration
                # comes only from the inner tuning rows.
                qtrain = outer_train[np.isfinite(raw[outer_train])]
                qtest = test_rows[np.isfinite(raw[test_rows])]
                if len(qtrain) == len(outer_train) and len(qtest) == len(test_rows):
                    qfit, qtune, _ = _inner_partition(qtrain, horizon=horizon)
                    tune_quantiles, test_quantiles, details = _fit_quantiles(
                        x, raw, qfit, qtune, qtest,
                    )
                    calibrated_quantiles: dict[float, np.ndarray] = {}
                    for q in QUANTILES:
                        offset = float(np.quantile(raw[qtune] - tune_quantiles[q], q))
                        calibrated_quantiles[q] = test_quantiles[q] + offset
                        for idx, act, pred in zip(qtest, raw[qtest], calibrated_quantiles[q]):
                            forecast_rows.append({"horizon": horizon, "fold": fold_name,
                                                  "feature_set": feature_name,
                                                  "model": "gradient_boosting_quantile", "task": "quantile",
                                                  "calibration_method": "inner_residual_shift",
                                                  "quantile": q, "canonical_timeline_index": int(idx),
                                                  "date": str(timeline.observation_date.iloc[idx]),
                                                  "actual": float(act), "predicted": float(pred)})
                    qmetric = quantile_forecast_metrics(raw[qtest], calibrated_quantiles)
                    for row in qmetric.to_dict("records"):
                        quantile_metric_rows.append({"horizon": horizon, "fold": fold_name,
                                                     "feature_set": feature_name,
                                                     "model": "gradient_boosting_quantile", **row})
                    model_records.extend({"horizon": horizon, "fold": fold_name,
                                          "feature_set": feature_name, "task": "quantile", **d}
                                         for d in details)

            # Regime thresholds are fit on outer-training ex-ante scales only.
            regime_train = scale[outer_train]
            regime_test = scale[test_rows]
            finite_train = regime_train[np.isfinite(regime_train)]
            if len(finite_train) >= 20:
                thresholds = fit_volatility_regime_thresholds(finite_train)
                regimes = apply_volatility_regimes(regime_test, thresholds)
                base_predictions = [row for key, rows in return_prediction_cache.items()
                                    if key[0] == horizon and key[1] == fold_name
                                    and key[3] == "raw_return"
                                    and key[4] == "ridge:uncalibrated" for row in rows]
                map_rows = {item["canonical_timeline_index"]: item for item in base_predictions}
                for regime in ("low_volatility", "medium_volatility", "high_volatility"):
                    idxs = [int(idx) for idx, label in zip(test_rows, regimes)
                            if label == regime and int(idx) in map_rows]
                    if len(idxs) < 3:
                        continue
                    actual = np.array([map_rows[idx]["actual"] for idx in idxs])
                    predicted = np.array([map_rows[idx]["predicted"] for idx in idxs])
                    metric = return_forecast_metrics(actual, predicted)
                    regime_rows.append({"horizon": horizon, "fold": fold_name,
                                        "feature_set": "all", "model": "ridge",
                                        "regime": regime, **metric})

    # Paired, date-aligned block-bootstrap loss comparisons; p-values are
    # corrected as one reported family after all comparisons are assembled.
    statistical_rows: list[dict[str, Any]] = []
    prediction_frame = pd.DataFrame(forecast_rows)
    for (h, fold, feature, formulation), block in prediction_frame.loc[
            prediction_frame.task.eq("raw_return")].groupby(
                ["horizon", "fold", "feature_set", "target_formulation"]):
        baseline = prediction_frame.loc[
            prediction_frame.horizon.eq(h) & prediction_frame.fold.eq(fold)
            & prediction_frame.feature_set.eq("baseline")
            & prediction_frame.model.eq("zero_return")
            & prediction_frame.target_formulation.eq("raw_return")
        ].set_index("canonical_timeline_index")
        if baseline.empty:
            continue
        for (model_name, calibration), candidate in block.loc[
                ~block.model.eq("zero_return")].groupby(["model", "calibration_method"]):
            candidate = candidate.set_index("canonical_timeline_index")
            common = baseline.index.intersection(candidate.index)
            if len(common) < 30:
                continue
            baseline_loss = np.square(baseline.loc[common, "actual"].to_numpy(float)
                                      - baseline.loc[common, "predicted"].to_numpy(float))
            candidate_loss = np.square(candidate.loc[common, "actual"].to_numpy(float)
                                       - candidate.loc[common, "predicted"].to_numpy(float))
            test = block_bootstrap_mean_test(
                baseline_loss - candidate_loss,
                replicates=bootstrap_replicates,
                seed=1729 + int(h) * 100 + len(statistical_rows),
            )
            statistical_rows.append({"horizon": h, "fold": fold, "feature_set": feature,
                                     "target_formulation": formulation,
                                     "comparison": f"{model_name}_{calibration}_vs_zero_return", **test})
    finite_p = [i for i, row in enumerate(statistical_rows)
                if np.isfinite(row.get("p_value_unadjusted", np.nan))]
    if finite_p:
        adjusted = holm_adjust([statistical_rows[i]["p_value_unadjusted"] for i in finite_p])
        for index, value in zip(finite_p, adjusted):
            statistical_rows[index]["p_value_holm"] = value

    # Costed deterministic trading simulations on every outer validation fold.
    backtest_rows: list[dict[str, Any]] = []
    benchmark_rows: list[dict[str, Any]] = []
    equity_curves: list[pd.DataFrame] = []
    for (h, fold, feature, formulation, model_calibration), records in return_prediction_cache.items():
        if not records:
            continue
        start = min(row["canonical_timeline_index"] for row in records)
        end = max(row["canonical_timeline_index"] for row in records)
        signals = np.zeros(end - start + 1, dtype=float)
        indices = np.array([row["canonical_timeline_index"] for row in records], dtype=int)
        predicted = np.array([row["predicted"] for row in records], dtype=float)
        signals[indices - start] = np.sign(predicted)
        price_slice = close[start:end + 1]
        date_slice = timeline.observation_date.astype(str).to_numpy()[start:end + 1]
        if not np.isfinite(price_slice).all():
            continue
        config = BacktestConfig(
            horizon=h, cost_bps_per_side=5.0, financing_bps_per_observation=0.0,
            position_size=1.0, max_leverage=1.0,
        )
        curve, trades = simulate_strategy(signals, price_slice, pd.Index(date_slice), config)
        curve["strategy"] = f"{feature}_{formulation}_{model_calibration}"
        equity_curves.append(curve)
        metrics = trading_metrics(curve, trades, annualization_periods=252)
        net = float(curve.equity.dropna().iloc[-1] - 1.0) if curve.equity.notna().any() else np.nan
        backtest_rows.append({"horizon": h, "fold": fold, "feature_set": feature,
                              "strategy": f"{feature}_{formulation}_{model_calibration}",
                              "net_return": net, "turnover": int(len(trades)),
                              "exposure": float(curve.position.abs().mean()),
                              **metrics})
        attribution = trade_log_return_attribution(trades, price_slice, pd.Index(date_slice)) if len(trades) else {}
        backtest_rows[-1].update({f"attribution_{k}": v for k, v in attribution.items()})

        # Predeclared volatility-target sizing uses only the outer-fold Ridge
        # volatility forecast. Missing or non-positive risk forecasts imply flat.
        if formulation == "raw_return" and model_calibration == "ridge:uncalibrated":
            vol_block = prediction_frame.loc[
                prediction_frame.horizon.eq(h) & prediction_frame.fold.eq(fold)
                & prediction_frame.feature_set.eq(feature)
                & prediction_frame.task.eq("volatility")
                & prediction_frame.model.eq("ridge")
            ].set_index("canonical_timeline_index")
            sized = np.zeros(len(indices), dtype=float)
            target_vol = float(DEFAULT_CONFIG["volatility_sizing"]["target_horizon_volatility"])
            max_exposure = float(DEFAULT_CONFIG["volatility_sizing"]["maximum_exposure"])
            for offset, idx in enumerate(indices):
                if idx in vol_block.index:
                    risk = float(vol_block.loc[idx, "predicted"])
                    if np.isfinite(risk) and risk > 0:
                        sized[offset] = np.sign(predicted[offset]) * min(max_exposure, target_vol / risk)
            sized_signal = np.zeros(end - start + 1, dtype=float)
            sized_signal[indices - start] = sized
            sized_config = BacktestConfig(
                horizon=h, cost_bps_per_side=5.0, financing_bps_per_observation=0.0,
                position_size=max_exposure, max_leverage=max_exposure,
            )
            sized_curve, sized_trades = simulate_strategy(
                sized_signal, price_slice, pd.Index(date_slice), sized_config,
            )
            strategy_name = f"{feature}_volatility_target_sizing"
            sized_curve["strategy"] = strategy_name
            equity_curves.append(sized_curve)
            sized_metrics = trading_metrics(sized_curve, sized_trades, annualization_periods=252)
            backtest_rows.append({
                "horizon": h, "fold": fold, "feature_set": feature,
                "strategy": strategy_name,
                "net_return": float(sized_curve.equity.dropna().iloc[-1] - 1.0)
                if sized_curve.equity.notna().any() else np.nan,
                "turnover": int(len(sized_trades)),
                "exposure": float(sized_curve.position.abs().mean()), **sized_metrics,
                "sizing_target_horizon_volatility": target_vol,
                "sizing_maximum_exposure": max_exposure,
                "sizing_risk_forecast": "outer_fold_ridge_future_realized_volatility",
            })
            sized_attribution = trade_log_return_attribution(
                sized_trades, price_slice, pd.Index(date_slice),
            ) if len(sized_trades) else {}
            backtest_rows[-1].update({f"attribution_{k}": v for k, v in sized_attribution.items()})

        # Direction strategy uses the predeclared 0.45/0.55 thresholds.
        if formulation == "raw_return" and model_calibration == "ridge:uncalibrated":
            pblock = prediction_frame.loc[
                prediction_frame.horizon.eq(h) & prediction_frame.fold.eq(fold)
                & prediction_frame.feature_set.eq(feature) & prediction_frame.task.eq("direction")
                & prediction_frame.model.eq("logistic_regression")
                & prediction_frame.calibration_method.eq("platt")
            ]
            if len(pblock):
                start_d = int(pblock.canonical_timeline_index.min())
                end_d = int(pblock.canonical_timeline_index.max())
                signal_d = np.zeros(end_d - start_d + 1)
                for item in pblock.itertuples():
                    if item.predicted >= 0.55:
                        signal_d[int(item.canonical_timeline_index) - start_d] = 1.0
                    elif item.predicted <= 0.45:
                        signal_d[int(item.canonical_timeline_index) - start_d] = -1.0
                curve_d, trades_d = simulate_strategy(
                    signal_d, close[start_d:end_d + 1],
                    pd.Index(timeline.observation_date.astype(str).to_numpy()[start_d:end_d + 1]), config,
                )
                curve_d["strategy"] = f"{feature}_direction_platt"
                equity_curves.append(curve_d)
                metric_d = trading_metrics(curve_d, trades_d, annualization_periods=252)
                backtest_rows.append({"horizon": h, "fold": fold, "feature_set": feature,
                                      "strategy": f"{feature}_direction_platt",
                                      "net_return": float(curve_d.equity.dropna().iloc[-1] - 1)
                                      if curve_d.equity.notna().any() else np.nan,
                                      "turnover": int(len(trades_d)),
                                      "exposure": float(curve_d.position.abs().mean()), **metric_d})

    # Baseline comparison and equity curves use aligned outer dates/costs.
    for h in horizons:
        for fold, train, test in _outer_folds(
                np.flatnonzero((np.arange(len(close)) + h < boundary)
                               & np.isfinite(target_frame[f"raw_log_return_h{h}"].to_numpy(float))
                               & x_full.notna().any(axis=1).to_numpy()), horizon=h):
            start, end = int(test[0]), int(test[-1])
            if not np.isfinite(close[start:end + 1]).all():
                continue
            dates_slice = pd.Index(timeline.observation_date.astype(str).to_numpy()[start:end + 1])
            for name, signal in (
                ("buy_and_hold", np.ones(end - start + 1)),
                ("always_long", np.ones(end - start + 1)),
                ("momentum", technical_benchmark_signals(close[:end + 1], momentum=True)[start:end + 1]),
                ("cash", np.zeros(end - start + 1)),
            ):
                curve, trades = simulate_strategy(signal, close[start:end + 1], dates_slice,
                                                  BacktestConfig(horizon=h, cost_bps_per_side=5.0))
                curve["strategy"] = name
                equity_curves.append(curve)
                metrics = trading_metrics(curve, trades, annualization_periods=252)
                benchmark_rows.append({"horizon": h, "fold": fold, "benchmark": name,
                                       "net_return": float(curve.equity.dropna().iloc[-1] - 1.0)
                                       if curve.equity.notna().any() else np.nan,
                                       "turnover": int(len(trades)),
                                       "exposure": float(curve.position.abs().mean()), **metrics})

    forecast_metric_frame = pd.DataFrame(forecast_metric_rows)
    class_metric_frame = pd.DataFrame(class_metric_rows)
    vol_metric_frame = pd.DataFrame(volatility_metric_rows)
    quantile_metric_frame = pd.DataFrame(quantile_metric_rows)
    calibration_frame = pd.DataFrame(calibration_rows)
    backtest_frame = pd.DataFrame(backtest_rows)
    benchmark_frame = pd.DataFrame(benchmark_rows)
    regime_frame = pd.DataFrame(regime_rows)
    _write_csv(run_dir / "forecast_predictions.csv", forecast_rows)
    forecast_metric_frame.to_csv(run_dir / "forecast_metrics.csv", index=False, float_format="%.17g")
    class_metric_frame.to_csv(run_dir / "classification_metrics.csv", index=False, float_format="%.17g")
    vol_metric_frame.to_csv(run_dir / "volatility_metrics.csv", index=False, float_format="%.17g")
    quantile_metric_frame.to_csv(run_dir / "quantile_metrics.csv", index=False, float_format="%.17g")
    calibration_frame.to_csv(run_dir / "calibration_comparison.csv", index=False, float_format="%.17g")
    pd.DataFrame(walk_forward_rows).to_csv(run_dir / "walk_forward_comparison.csv", index=False,
                                           float_format="%.17g")
    backtest_frame.to_csv(run_dir / "backtest_metrics.csv", index=False, float_format="%.17g")
    benchmark_frame.to_csv(run_dir / "benchmark_comparison.csv", index=False, float_format="%.17g")
    pd.DataFrame(statistical_rows).to_csv(run_dir / "statistical_comparison.csv", index=False,
                                          float_format="%.17g")
    pd.concat(equity_curves, ignore_index=True).to_csv(run_dir / "equity_curves.csv", index=False,
                                                       float_format="%.17g")
    pd.DataFrame(model_records).to_json(run_dir / "model_metadata.json", orient="records", indent=2)
    target_config = {
        **DEFAULT_CONFIG,
        "horizons": list(horizons), "feature_sets": list(feature_sets),
        "kernel_regression": {
            **DEFAULT_CONFIG["kernel_regression"],
            "bandwidth_candidates": list(kernel_bandwidth_candidates),
        },
        "autogluon_included": include_autogluon,
        "autogluon_time_limit_seconds": autogluon_time_limit,
        "bootstrap_replicates": bootstrap_replicates,

        "dataset_path": str(dataset.resolve()),
        "dataset_manifest_sha256": _sha256(dataset / "manifest.json"),
        "dataset_contract_version": contract.get("contract_version"),
        "dataset_feature_columns": list(x_full.columns),
        "canonical_timeline_rows": int(len(timeline)),
        "canonical_timeline_start": str(timeline.observation_date.iloc[0]),
        "canonical_timeline_end": str(timeline.observation_date.iloc[-1]),
    }
    config_json = json.dumps(target_config, indent=2, sort_keys=True, allow_nan=False) + "\n"
    (run_dir / "experiment_config.json").write_text(config_json, encoding="utf-8")
    dataset_manifest = {
        "dataset_path": str(dataset.resolve()),
        "dataset_manifest_sha256": _sha256(dataset / "manifest.json"),
        "dataset_contract_sha256": _sha256(dataset / "contract.json"),
        "canonical_timeline_sha256": _sha256(dataset / "canonical_timeline.csv"),
        "dataset_fingerprint": contract.get("provenance", {}).get("evidence", {}),
        "feature_columns": list(x_full.columns),
        "row_count_model_matrix": int(len(row_indices)),
        "row_count_canonical_timeline": int(len(timeline)),

    }
    (run_dir / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8",
    )
    dates_prefix = datetime.now(UTC).strftime("%Y-%m-%d")
    figure_files = _build_figures(
        run_dir, dates_prefix, targets_long, prediction_frame, forecast_metric_frame,
        class_metric_frame, vol_metric_frame, quantile_metric_frame, backtest_frame,
        equity_curves, regime_frame,
    )
    (run_dir / "figures.json").write_text(json.dumps(figure_files, indent=2) + "\n", encoding="utf-8")
    report_lines = [
        "# Unified Gold ML Research", "",
        "This report contains exploratory nested walk-forward estimates on the dataset named in `dataset_manifest.json`; source-use rights were not verified by this runner.",
        "The development boundary is strict: every target origin satisfies `origin + horizon < 2064`.",
        "These results are not point-in-time validated and do not establish live trading performance.", "",
        "## Forecast results", "",
        _markdown_table(forecast_metric_frame.groupby(
            ["horizon", "task", "model", "feature_set"], as_index=False,
        ).mean(numeric_only=True)) if len(forecast_metric_frame) else "No return forecast metrics were produced.",
        "", "## Direction classification", "",
        _markdown_table(class_metric_frame.groupby(
            ["horizon", "model", "feature_set"], as_index=False,
        ).mean(numeric_only=True)) if len(class_metric_frame) else "No classifier metrics were produced.",
        "", "## Volatility forecasts", "",
        _markdown_table(vol_metric_frame.groupby(
            ["horizon", "model", "feature_set"], as_index=False,
        ).mean(numeric_only=True)) if len(vol_metric_frame) else "No volatility metrics were produced.",
        "", "## Quantile forecasts", "",
        _markdown_table(quantile_metric_frame.groupby(
            ["horizon", "model", "feature_set", "quantile"], as_index=False,
        ).mean(numeric_only=True)) if len(quantile_metric_frame) else "No quantile metrics were produced.",
        "", "## Trading", "",
        _markdown_table(backtest_frame.groupby(
            ["horizon", "strategy"], as_index=False,
        ).mean(numeric_only=True)) if len(backtest_frame) else "No trading metrics were produced.",
        "", "## Limitations", "",
        "Development folds are exploratory; previously inspected intervals are not independent final-test evidence.",
        "Trading costs use the frozen five basis points per side and zero financing assumptions.",
        "Source clocks and bar-completion times remain unverified unless separately established by the dataset evidence.",
        "See the CSV artifacts and manifest for fold-level rows, sample counts, fingerprints, and hashes.",
    ]
    (run_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    artifact_files = sorted(path for path in run_dir.rglob("*") if path.is_file() and path.name != "manifest.json")
    manifest = {
        **native_benchmark_metadata(),
        "schema_version": 1,
        "status": "COMPLETED_EXPLORATORY_REAL_DATA",
        "created_at_utc": datetime.now(UTC).isoformat(),

        "experiment_config_sha256": _sha256(run_dir / "experiment_config.json"),
        "dataset_manifest_sha256": _sha256(dataset / "manifest.json"),
        "model_versions": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": _package_version("scikit-learn"),
            "autogluon": _package_version("autogluon") if include_autogluon else None,
        },
        "fold_definitions": {str(h): [
            {"fold": fold, "training_rows": int(len(train)), "validation_rows": int(len(test)),
             "training_max_canonical_index": int(train[-1]),
             "validation_min_canonical_index": int(test[0]),
             "strict_boundary": BOUNDARY}
            for fold, train, test in _outer_folds(
                np.flatnonzero((np.arange(len(close)) + h < BOUNDARY)
                               & np.isfinite(target_frame[f"raw_log_return_h{h}"].to_numpy(float))
                               & x_full.notna().any(axis=1).to_numpy()), horizon=h)
        ] for h in horizons},
        "sample_counts": {
            "canonical_timeline": int(len(timeline)), "model_matrix_rows": int(len(row_indices)),
            "forecast_prediction_rows": int(len(forecast_rows)),
            "return_metric_rows": int(len(forecast_metric_frame)),
            "classification_metric_rows": int(len(class_metric_frame)),
            "volatility_metric_rows": int(len(vol_metric_frame)),
            "quantile_metric_rows": int(len(quantile_metric_frame)),
            "backtest_metric_rows": int(len(backtest_frame)),
        },
        "artifacts": {str(path.relative_to(run_dir)): {
            "sha256": _sha256(path), "bytes": path.stat().st_size,
        } for path in artifact_files},
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8",
    )
    return {"output_dir": run_dir, "manifest": manifest}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/figures/gold_unified_ml_research"))
    parser.add_argument("--config", type=Path, help="JSON configuration with horizons, feature_sets, and model settings")
    parser.add_argument("--horizons", type=int, nargs="+")
    parser.add_argument("--feature-sets", choices=FEATURE_SET_NAMES, nargs="+")
    autogluon_group = parser.add_mutually_exclusive_group()
    autogluon_group.add_argument("--skip-autogluon", action="store_true")
    autogluon_group.add_argument("--include-autogluon", action="store_true")
    parser.add_argument("--autogluon-time-limit", type=int)
    parser.add_argument("--bootstrap-replicates", type=int)
    parser.add_argument("--run-all", action="store_true", help="execute every configured target, metric, and backtest")
    args = parser.parse_args(argv)
    if not args.run_all:
        parser.error("--run-all is required; this command does not generate configuration-only artifacts")
    config: dict[str, Any] = {}
    if args.config:
        try:
            config = json.loads(args.config.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"cannot read JSON configuration {args.config}: {exc}")
        if not isinstance(config, dict):
            parser.error("configuration root must be a JSON object")
    horizons = args.horizons if args.horizons is not None else config.get("horizons", DEFAULT_HORIZONS)
    feature_sets = (args.feature_sets if args.feature_sets is not None
                    else config.get("feature_sets", FEATURE_SET_NAMES))
    include_autogluon = (False if args.skip_autogluon else
                         True if args.include_autogluon else
                         bool(config.get("autogluon_included", True)))
    kernel_config = config.get("kernel_regression", {})
    if not isinstance(kernel_config, dict):
        parser.error("kernel_regression configuration must be a JSON object")
    kernel_bandwidth_candidates = tuple(kernel_config.get(
        "bandwidth_candidates", DEFAULT_CONFIG["kernel_regression"]["bandwidth_candidates"],
    ))
    result = run_unified_research(
        args.dataset, args.output,
        horizons=tuple(horizons), feature_sets=tuple(feature_sets),
        include_autogluon=include_autogluon,
        autogluon_time_limit=(args.autogluon_time_limit or
                              config.get("autogluon_time_limit_seconds", 30)),
        bootstrap_replicates=(args.bootstrap_replicates or config.get("bootstrap_replicates", 1000)),
        kernel_bandwidth_candidates=kernel_bandwidth_candidates,
    )
    print(json.dumps({"output_dir": str(result["output_dir"]),
                      "status": result["manifest"]["status"],
                      "samples": result["manifest"]["sample_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
