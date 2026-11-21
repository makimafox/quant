"""Run a clearly synthetic end-to-end target/calibration software demo.

This runner never reads the Gold dataset. Its outputs validate pipeline
integration only and cannot support empirical Gold conclusions.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import tempfile
import time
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

from quant.models.metrics import block_bootstrap_mean_test, holm_adjust
from quant.models.research_pipeline import _fit_predict, _inner_split
from quant.models.target_research import (
    apply_calibrator,
    apply_volatility_regimes,
    assert_purged_temporal_partition,
    classification_forecast_metrics,
    classification_reliability,
    construct_gold_targets,
    fit_linear_calibrator,
    fit_shrinkage_calibrator,
    fit_volatility_regime_thresholds,
    fit_variance_scaler,
    invert_volatility_normalized_forecast,
    purged_inner_walk_forward_folds,
    quantile_forecast_metrics,
    return_forecast_metrics,
    return_metrics_by_regime,
    target_distribution_tables,
    volatility_baseline_forecasts,
    volatility_forecast_metrics,
)


def make_synthetic_market(n_rows: int, seed: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Generate a causal synthetic close series and 117 origin-time features."""
    rng = np.random.default_rng(seed)
    latent = np.zeros(n_rows)
    latent_noise = rng.normal(size=n_rows)
    for i in range(1, n_rows):
        latent[i] = 0.82 * latent[i - 1] + 0.57 * latent_noise[i]
    regime = np.where((np.arange(n_rows) // 180) % 2 == 0, 0.0025, 0.006)
    noise = rng.normal(size=n_rows)
    daily_return = np.zeros(n_rows)
    daily_return[0] = regime[0] * noise[0]
    for i in range(1, n_rows):
        # Feature at origin i-1 has a weak, known relation to return i.
        daily_return[i] = 0.00018 * latent[i - 1] + regime[i] * noise[i]
    close = 2000.0 * np.exp(np.cumsum(daily_return))

    feature_data: dict[str, np.ndarray] = {
        "signal": latent,
        "return_lag_1": np.r_[0.0, daily_return[:-1]],
        "return_lag_2": np.r_[0.0, 0.0, daily_return[:-2]],
    }
    for window in (5, 10, 20, 40):
        feature_data[f"rolling_vol_{window}"] = (
            pd.Series(daily_return).shift(1).rolling(window, min_periods=2).std().fillna(0).to_numpy()
        )
        feature_data[f"momentum_{window}"] = (
            pd.Series(daily_return).shift(1).rolling(window, min_periods=1).sum().fillna(0).to_numpy()
        )
    while len(feature_data) < 117:
        name = f"noise_{len(feature_data):03d}"
        x = rng.normal(size=n_rows)
        feature_data[name] = x
    features = pd.DataFrame(feature_data).iloc[:, :117]
    return close, features


def _ridge_pipeline(alpha: float) -> Any:
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))


def _select_ridge_alpha(
    x: pd.DataFrame,
    target: np.ndarray,
    raw_target: np.ndarray,
    scale: np.ndarray,
    outer_train: np.ndarray,
    *,
    horizon: int,
    boundary: int,
    normalized: bool,
) -> tuple[float, list[dict[str, Any]]]:
    inner_folds = purged_inner_walk_forward_folds(
        outer_train, horizon=horizon, boundary=boundary,
        minimum_outer_rows=300, minimum_fit_rows=100, minimum_validation_rows=30,
    )
    if not inner_folds:
        return 10.0, []
    rows = []
    for alpha in (0.1, 10.0, 100.0):
        errors = []
        for inner_name, fit_rows, validation_rows in inner_folds:
            fit_rows = fit_rows[np.isfinite(target[fit_rows])]
            validation_rows = validation_rows[np.isfinite(target[validation_rows])]
            if len(fit_rows) < 100 or len(validation_rows) < 30:
                continue
            model = _ridge_pipeline(alpha)
            model.fit(x.iloc[fit_rows], target[fit_rows])
            predicted = model.predict(x.iloc[validation_rows])
            if normalized:
                predicted = invert_volatility_normalized_forecast(predicted, scale[validation_rows])
            errors.extend((predicted - raw_target[validation_rows]).tolist())
            rows.append({"inner_fold": inner_name, "alpha": alpha,
                         "validation_rows": len(validation_rows),
                         "validation_raw_rmse": float(np.sqrt(np.mean(np.square(
                             predicted - raw_target[validation_rows]
                         ))))})
        if errors:
            rows.append({"inner_fold": "pooled", "alpha": alpha,
                         "validation_rows": len(errors),
                         "validation_raw_rmse": float(np.sqrt(np.mean(np.square(errors))))})
    pooled = [row for row in rows if row["inner_fold"] == "pooled"]
    selected = min(pooled, key=lambda row: row["validation_raw_rmse"])["alpha"] if pooled else 10.0
    return float(selected), rows


def _outer_folds(boundary: int, horizon: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    first = boundary // 2
    blocks = np.array_split(np.arange(first, boundary), 3)
    result = []
    for number, block in enumerate(blocks, start=1):
        if not len(block):
            continue
        validation = block[block + horizon < boundary]
        if len(validation) < 30:
            continue
        start = int(validation[0])
        train = np.arange(max(0, start - horizon), dtype=int)
        assert_purged_temporal_partition(train, validation, horizon=horizon, boundary=boundary)
        result.append((f"walk_forward_{number}", train, validation))
    return result


def _append_prediction(rows: list[dict[str, Any]], **values: Any) -> None:
    row = {
        "task": None, "target_variant": None, "horizon": None, "fold": None,
        "origin_index": None, "feature_config": None, "model": None,
        "calibration": None, "actual_raw_return": np.nan,
        "predicted_raw_return": np.nan, "actual_direction": np.nan,
        "predicted_direction_probability": np.nan,
        "actual_realized_volatility": np.nan, "predicted_realized_volatility": np.nan,
        "quantile_05": np.nan, "quantile_50": np.nan, "quantile_95": np.nan,
        "training_time_seconds": np.nan,
    }
    row.update(values)
    rows.append(row)


def _paired_comparison_table(predictions: pd.DataFrame, *, seed: int) -> pd.DataFrame:
    """Paired squared-error comparisons with circular block-bootstrap tests."""
    returns = predictions[predictions.task.eq("return")].copy()
    rows: list[dict[str, Any]] = []
    for (horizon, fold), fold_data in returns.groupby(["horizon", "fold"]):
        baseline_data = fold_data[(fold_data.feature_config == "baseline") &
                                  (fold_data.calibration == "none")]
        for baseline_name in ("zero_return", "historical_mean"):
            baseline = baseline_data[baseline_data.model == baseline_name].set_index("origin_index")
            if baseline.empty:
                continue
            candidates = fold_data[(fold_data.feature_config == "stable30") &
                                   (fold_data.model.isin(["Ridge", "AutoGluon"]))]
            for key, candidate in candidates.groupby(
                ["target_variant", "model", "calibration"], dropna=False,
            ):
                target_variant, model_name, calibration_name = key
                candidate = candidate.set_index("origin_index").sort_index()
                common = candidate.index.intersection(baseline.index)
                if len(common) < 30:
                    continue
                actual = candidate.loc[common, "actual_raw_return"].to_numpy(float)
                candidate_pred = candidate.loc[common, "predicted_raw_return"].to_numpy(float)
                reference_pred = baseline.loc[common, "predicted_raw_return"].to_numpy(float)
                differences = (candidate_pred - actual) ** 2 - (reference_pred - actual) ** 2
                boot = block_bootstrap_mean_test(
                    differences, replicates=500,
                    seed=seed + int(horizon) * 100 + len(rows),
                )
                rows.append({
                    "comparison_family": "model_vs_baseline",
                    "horizon": int(horizon), "fold": fold,
                    "target_variant": target_variant, "model": model_name,
                    "calibration": calibration_name, "reference": baseline_name,
                    "n": int(len(common)),
                    "candidate_rmse": float(np.sqrt(np.mean((candidate_pred - actual) ** 2))),
                    "reference_rmse": float(np.sqrt(np.mean((reference_pred - actual) ** 2))),
                    "mean_squared_error_difference": float(np.mean(differences)),
                    **boot,
                })
        raw_data = fold_data[(fold_data.feature_config == "stable30") &
                             (fold_data.model == "Ridge") &
                             (fold_data.target_variant.isin(["raw", "volatility_normalized"]))]
        for (model_name, calibration_name), group in raw_data.groupby(["model", "calibration"]):
            raw = group[group.target_variant == "raw"].set_index("origin_index").sort_index()
            normalized = group[group.target_variant == "volatility_normalized"].set_index("origin_index").sort_index()
            common = raw.index.intersection(normalized.index)
            if len(common) < 30:
                continue
            actual = raw.loc[common, "actual_raw_return"].to_numpy(float)
            raw_pred = raw.loc[common, "predicted_raw_return"].to_numpy(float)
            normalized_pred = normalized.loc[common, "predicted_raw_return"].to_numpy(float)
            differences = (normalized_pred - actual) ** 2 - (raw_pred - actual) ** 2
            boot = block_bootstrap_mean_test(
                differences, replicates=500,
                seed=seed + int(horizon) * 100 + len(rows),
            )
            rows.append({
                "comparison_family": "normalized_vs_raw",
                "horizon": int(horizon), "fold": fold,
                "target_variant": "volatility_normalized", "model": model_name,
                "calibration": calibration_name, "reference": "raw",
                "n": int(len(common)),
                "candidate_rmse": float(np.sqrt(np.mean((normalized_pred - actual) ** 2))),
                "reference_rmse": float(np.sqrt(np.mean((raw_pred - actual) ** 2))),
                "mean_squared_error_difference": float(np.mean(differences)),
                **boot,
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_value_holm"] = np.nan
        for _, indexes in result.groupby(["comparison_family", "horizon"]).groups.items():
            result.loc[indexes, "p_value_holm"] = holm_adjust(
                result.loc[indexes, "p_value_unadjusted"].astype(float).tolist(),
            )
    return result


def _write_figures(output: Path, tables: dict[str, pd.DataFrame], predictions: pd.DataFrame) -> list[Path]:
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    def save(number: int, title: str, draw: Any) -> None:
        fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
        draw(ax)
        ax.set_title(title)
        ax.grid(alpha=0.22)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend()
        stem = figures / f"{number:02d}_{title.lower().replace(' ', '_').replace('/', '_')}"
        for ext in ("png", "svg", "pdf"):
            path = stem.with_suffix(f".{ext}")
            fig.savefig(path, dpi=300 if ext == "png" else None)
            created.append(path)
        plt.close(fig)

    dist = tables["target_distribution_summary"]
    auto = tables["target_autocorrelation"]
    comparison = tables["target_comparison"]
    calibration = tables["forecast_calibration"]
    dispersion = tables["prediction_dispersion"]
    direction = tables["direction_classification_metrics"]
    reliability = tables["direction_reliability"]
    vol = tables["volatility_forecast_metrics"]
    quantile = tables["probabilistic_forecast_metrics"]
    walk = tables["walk_forward_target_comparison"]
    regime = tables["regime_performance"]

    save(1, "Target Distribution by Horizon", lambda ax: [
        ax.boxplot(predictions.loc[(predictions.task == "return") &
                                   (predictions.target_variant == "raw") &
                                   (predictions.horizon == h), "actual_raw_return"].dropna(),
                   positions=[h], widths=0.6)
        for h in sorted(predictions.horizon.dropna().unique())
    ])
    acf = auto[(auto.segment == "development") & auto.target.str.startswith("raw_log_return")]
    save(2, "Return Autocorrelation", lambda ax: ax.plot(
        acf.horizon, acf.autocorrelation_lag_1, marker="o", label="raw forward return",
    ))
    save(3, "Target Noise and Dispersion", lambda ax: ax.bar(
        dist[(dist.segment == "development") & dist.target.str.startswith("raw_log_return")].horizon,
        dist[(dist.segment == "development") & dist.target.str.startswith("raw_log_return")]["std"],
    ))
    raw = predictions[(predictions.task == "return") & (predictions.target_variant == "raw") &
                      (predictions.model == "Ridge") & (predictions.calibration == "none")]
    norm = predictions[(predictions.task == "return") & (predictions.target_variant == "volatility_normalized") &
                       (predictions.model == "Ridge") & (predictions.calibration == "none")]
    save(4, "Raw vs Volatility-normalized Forecasts", lambda ax: [
        ax.scatter(frame.actual_raw_return, frame.predicted_raw_return, s=8, alpha=.35, label=label)
        for frame, label in ((raw, "raw"), (norm, "volatility-normalized"))
    ])
    if not reliability.empty:
        pooled = reliability.assign(
            weighted_probability=reliability.mean_probability * reliability.n,
            weighted_rate=reliability.observed_positive_rate * reliability.n,
        ).groupby("bin", as_index=False).agg(
            n=("n", "sum"), weighted_probability=("weighted_probability", "sum"),
            weighted_rate=("weighted_rate", "sum"),
        )
        pooled["mean_probability"] = pooled.weighted_probability / pooled.n
        pooled["observed_positive_rate"] = pooled.weighted_rate / pooled.n
        def draw_reliability(ax: Any) -> None:
            ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="ideal")
            ax.plot(pooled.mean_probability, pooled.observed_positive_rate,
                    marker="o", label="pooled folds/horizons")
            ax.set(xlabel="Mean predicted probability", ylabel="Observed positive rate",
                   xlim=(0, 1), ylim=(0, 1))
            ax.legend()
        save(5, "Direction Classification Calibration", draw_reliability)
    else:
        save(5, "Direction Classification Calibration", lambda ax: ax.text(.5, .5, "no scores", ha="center"))
    volatility_summary = vol.groupby(["horizon", "model"], as_index=False).qlike.mean()
    def draw_volatility(ax: Any) -> None:
        for model_name, group in volatility_summary.groupby("model"):
            ax.plot(group.horizon, group.qlike, marker="o", label=model_name)
        ax.set(xlabel="Forecast horizon", ylabel="Mean QLIKE (lower is better)")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.legend()
    save(6, "Volatility Forecast Comparison", draw_volatility)
    if not quantile.empty:
        save(7, "Quantile Forecast Coverage", lambda ax: [
            ax.scatter([0.90], [g["interval_5_95_coverage"].iloc[0]], label=f"H{h}")
            for h, g in quantile.groupby("horizon")
        ])
    else:
        save(7, "Quantile Forecast Coverage", lambda ax: ax.text(.5, .5, "no scores", ha="center"))
    compression = dispersion[(dispersion.model == "Ridge") & (dispersion.feature_config == "stable30")]
    compression = compression.groupby(["horizon", "target_variant"], as_index=False).dispersion_ratio.mean()
    save(8, "Prediction Compression", lambda ax: [
        ax.plot(g.horizon, g.dispersion_ratio, marker="o", label=target)
        for target, g in compression.groupby("target_variant")
    ])
    cal = calibration[(calibration.model == "Ridge") & (calibration.feature_config == "stable30")]
    cal = cal[cal.target_variant.isin(["raw", "volatility_normalized"])]
    cal = cal.groupby(["horizon", "target_variant", "calibration"], as_index=False).rmse.mean()
    methods = ["none", "linear", "shrinkage", "variance_scaling"]
    def draw_calibration(ax: Any) -> None:
        for (h, target), group in cal.groupby(["horizon", "target_variant"]):
            ordered = group.set_index("calibration").reindex(methods).dropna(subset=["rmse"])
            ax.plot(np.arange(len(ordered)), ordered.rmse, marker="o", label=f"H{h} {target}")
        ax.set_xticks(np.arange(len(methods)), methods)
        ax.set(xlabel="Calibration method", ylabel="Mean outer-fold RMSE")
    save(9, "Forecast Calibration Before After", draw_calibration)
    wfo = walk[(walk.model == "Ridge") & (walk.feature_config == "stable30") &
               (walk.calibration == "none")]
    save(10, "Walk-forward Performance", lambda ax: [
        ax.plot(g.fold, g.rmse, marker="o", label=target)
        for target, g in wfo.groupby("target_variant")
    ])
    if not regime.empty:
        regime_summary = regime.groupby(["horizon", "regime"], as_index=False).rmse.mean()
        def draw_regime(ax: Any) -> None:
            regimes = ["low_volatility", "medium_volatility", "high_volatility"]
            horizons = sorted(regime_summary.horizon.unique())
            x = np.arange(len(regimes))
            width = .8 / max(len(horizons), 1)
            for i, h in enumerate(horizons):
                values = regime_summary[regime_summary.horizon == h].set_index("regime").rmse
                ax.bar(x + (i - (len(horizons) - 1) / 2) * width,
                       [values.get(label, np.nan) for label in regimes], width, label=f"H{h}")
            ax.set_xticks(x, ["low", "medium", "high"])
            ax.set(xlabel="Training-derived volatility regime", ylabel="Mean RMSE")
            ax.legend()
        save(11, "Forecast Performance by Regime", draw_regime)
    else:
        save(11, "Forecast Performance by Regime", lambda ax: ax.text(.5, .5, "no scores", ha="center"))
    baseline_compare = comparison[
        (comparison.target_variant == "raw") & (comparison.calibration == "none") &
        (((comparison.feature_config == "stable30") & comparison.model.isin(["Ridge", "AutoGluon"])) |
         comparison.model.isin(["zero_return", "historical_mean"]))
    ].groupby(["horizon", "model"], as_index=False).rmse.mean()
    def draw_baselines(ax: Any) -> None:
        model_names = ["zero_return", "historical_mean", "Ridge", "AutoGluon"]
        hs = sorted(baseline_compare.horizon.unique())
        x = np.arange(len(hs))
        width = .8 / len(model_names)
        for i, model_name in enumerate(model_names):
            values = baseline_compare[baseline_compare.model == model_name].set_index("horizon").rmse
            ax.bar(x + (i - (len(model_names) - 1) / 2) * width,
                   [values.get(h, np.nan) for h in hs], width, label=model_name)
        ax.set_xticks(x, [f"H{h}" for h in hs])
        ax.set(xlabel="Forecast horizon", ylabel="Return RMSE")
        ax.legend()
    save(12, "Baseline Comparison", draw_baselines)
    return created


def run_synthetic_demo(
    output_dir: str | Path,
    *,
    n_rows: int = 2064,
    boundary: int = 2064,
    seed: int = 1729,
    include_autogluon: bool = True,
    ag_time_limit_seconds: int = 5,
) -> dict[str, Any]:
    """Execute all task families on synthetic data and write a complete bundle."""
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty run directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    close, features = make_synthetic_market(n_rows, seed)
    if boundary > n_rows or boundary < 1200:
        raise ValueError("boundary must be <= n_rows and >= 1200 for nested folds")
    targets = construct_gold_targets(close, (1, 5, 20), volatility_window=20)
    dist_summary, autocorr = target_distribution_tables(close, boundary=boundary)
    feature_configs = {
        "gold_only": features.columns[:8].tolist(),
        "stable30": features.columns[:30].tolist(),
        "full117": features.columns[:117].tolist(),
    }
    outer_task: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    model_ids: set[str] = set()
    horizons = (1, 5, 20)
    for horizon in horizons:
        raw_y = targets[f"raw_log_return_h{horizon}"].to_numpy(float)
        normalized_y = targets[f"volatility_normalized_return_h{horizon}"].to_numpy(float)
        scale = targets[f"ex_ante_volatility_scale_h{horizon}"].to_numpy(float)
        direction_y = targets[f"direction_h{horizon}"].to_numpy(float)
        vol_y = targets[f"future_realized_volatility_h{horizon}"].to_numpy(float)
        baselines = volatility_baseline_forecasts(close, horizon)
        for fold, train_origins, test_origins in _outer_folds(boundary, horizon):
            train_origins = train_origins[np.isfinite(raw_y[train_origins])]
            test_origins = test_origins[np.isfinite(raw_y[test_origins])]
            if len(train_origins) < 300 or len(test_origins) < 30:
                continue
            # Hold out an inner chronological tail for calibration. Fit rows
            # and calibration rows are separated by the horizon purge.
            fit_rows, calibration_rows = _inner_split(
                int(test_origins[0]) - horizon, horizon,
                candidate_indices=train_origins,
            )
            assert_purged_temporal_partition(
                fit_rows, calibration_rows, horizon=horizon, boundary=boundary,
            )
            for feature_config, columns in feature_configs.items():
                x = features.loc[:, columns]
                for target_variant, target_vector, normalized in (
                    ("raw", raw_y, False),
                    ("volatility_normalized", normalized_y, True),
                ):
                    valid_fit = fit_rows[np.isfinite(target_vector[fit_rows])]
                    valid_cal = calibration_rows[np.isfinite(target_vector[calibration_rows])]
                    valid_test = test_origins[np.isfinite(target_vector[test_origins])]
                    if min(len(valid_fit), len(valid_cal), len(valid_test)) == 0:
                        continue
                    alpha, inner_rows = _select_ridge_alpha(
                        x, target_vector, raw_y, scale, train_origins, horizon=horizon,
                        boundary=boundary, normalized=normalized,
                    )
                    for inner_row in inner_rows:
                        selection_rows.append({"horizon": horizon, "fold": fold,
                                               "target_variant": target_variant,
                                               "feature_config": feature_config, **inner_row})
                    model = _ridge_pipeline(alpha)
                    start_time = time.perf_counter()
                    model.fit(x.iloc[valid_fit], target_vector[valid_fit])
                    fit_seconds = time.perf_counter() - start_time
                    predicted_cal = model.predict(x.iloc[valid_cal])
                    predicted_test = model.predict(x.iloc[valid_test])
                    if normalized:
                        predicted_cal = invert_volatility_normalized_forecast(predicted_cal, scale[valid_cal])
                        predicted_test = invert_volatility_normalized_forecast(predicted_test, scale[valid_test])
                    calibration_methods: list[tuple[str, dict[str, Any] | None]] = [("none", None)]
                    for name, fitter in (("linear", fit_linear_calibrator),
                                         ("shrinkage", fit_shrinkage_calibrator),
                                         ("variance_scaling", fit_variance_scaler)):
                        try:
                            calibration_methods.append((name, fitter(raw_y[valid_cal], predicted_cal)))
                        except ValueError:
                            continue
                    for calibration_name, mapping in calibration_methods:
                        scored_prediction = (predicted_test if mapping is None
                                             else apply_calibrator(predicted_test, mapping))
                        model_ids.add(f"Ridge(alpha={alpha:g})")
                        for origin, actual, forecast in zip(valid_test, raw_y[valid_test], scored_prediction):
                            _append_prediction(
                                prediction_rows, task="return", target_variant=target_variant,
                                horizon=horizon, fold=fold, origin_index=int(origin),
                                feature_config=feature_config, model="Ridge",
                                calibration=calibration_name, actual_raw_return=float(actual),
                                predicted_raw_return=float(forecast), training_time_seconds=float(fit_seconds),
                            )
                # AutoGluon is used for the fixed Stable-30 raw-return reference.
                if include_autogluon and feature_config == "stable30":
                    ag_fit = fit_rows[np.isfinite(raw_y[fit_rows])]
                    ag_cal = calibration_rows[np.isfinite(raw_y[calibration_rows])]
                    ag_test = test_origins[np.isfinite(raw_y[test_origins])]
                    with tempfile.TemporaryDirectory(prefix="gold-target-ag-") as temp:
                        started = time.perf_counter()
                        tune_pred, test_pred, details = _fit_predict(
                            "autogluon", x, raw_y, ag_fit, ag_cal, ag_test,
                            model_dir=Path(temp) / "predictor", time_limit=ag_time_limit_seconds,
                        )
                        fit_seconds = time.perf_counter() - started
                    model_ids.add(f"AutoGluon:{details.get('best_model', 'unknown')}")
                    for origin, actual, forecast in zip(ag_test, raw_y[ag_test], test_pred):
                        _append_prediction(
                            prediction_rows, task="return", target_variant="raw", horizon=horizon,
                            fold=fold, origin_index=int(origin), feature_config=feature_config,
                            model="AutoGluon", calibration="none", actual_raw_return=float(actual),
                            predicted_raw_return=float(forecast), training_time_seconds=float(fit_seconds),
                        )

            # Classification, future volatility, and quantiles use the frozen
            # Stable-30 feature configuration and training-only pipelines.
            x = features.loc[:, feature_configs["stable30"]]
            class_fit = fit_rows[np.isfinite(direction_y[fit_rows])]
            class_test = test_origins[np.isfinite(direction_y[test_origins])]
            class_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                        LogisticRegression(C=1.0, max_iter=500, random_state=seed))
            model_ids.add("LogisticRegression(C=1.0)")
            start_time = time.perf_counter()
            class_model.fit(x.iloc[class_fit], direction_y[class_fit].astype(int))
            class_seconds = time.perf_counter() - start_time
            probabilities = class_model.predict_proba(x.iloc[class_test])[:, 1]
            prevalence = float(np.mean(direction_y[class_fit]))
            for origin, actual, probability in zip(class_test, direction_y[class_test], probabilities):
                _append_prediction(prediction_rows, task="direction", target_variant="direction",
                                   horizon=horizon, fold=fold, origin_index=int(origin),
                                   feature_config="stable30", model="LogisticRegression",
                                   calibration="none", actual_direction=float(actual),
                                   predicted_direction_probability=float(probability),
                                   training_time_seconds=float(class_seconds))
                _append_prediction(prediction_rows, task="direction", target_variant="direction",
                                   horizon=horizon, fold=fold, origin_index=int(origin),
                                   feature_config="stable30", model="prevalence_baseline",
                                   calibration="none", actual_direction=float(actual),
                                   predicted_direction_probability=prevalence)
            # Volatility target model and three historical-only baselines.
            vol_fit = fit_rows[np.isfinite(vol_y[fit_rows])]
            vol_test = test_origins[np.isfinite(vol_y[test_origins])]
            vol_model = _ridge_pipeline(10.0)
            model_ids.update({"Ridge(volatility, alpha=10)", "persistence_volatility",
                              "rolling_volatility", "EWMA_volatility"})
            started = time.perf_counter()
            vol_model.fit(x.iloc[vol_fit], vol_y[vol_fit])
            vol_seconds = time.perf_counter() - started
            vol_prediction = np.maximum(vol_model.predict(x.iloc[vol_test]), 0.0)
            for model_name, predicted in (
                ("Ridge", vol_prediction),
                ("persistence", baselines.loc[vol_test, "persistence_volatility_forecast"].to_numpy(float)),
                ("rolling", baselines.loc[vol_test, "rolling_volatility_forecast"].to_numpy(float)),
                ("ewma", baselines.loc[vol_test, "ewma_volatility_forecast"].to_numpy(float)),
            ):
                valid = np.isfinite(predicted) & np.isfinite(vol_y[vol_test])
                for origin, actual, forecast in zip(vol_test[valid], vol_y[vol_test][valid], predicted[valid]):
                    _append_prediction(prediction_rows, task="volatility", target_variant="future_realized_volatility",
                                       horizon=horizon, fold=fold, origin_index=int(origin),
                                       feature_config="stable30", model=model_name, calibration="none",
                                       actual_realized_volatility=float(actual),
                                       predicted_realized_volatility=float(forecast),
                                       training_time_seconds=float(vol_seconds) if model_name == "Ridge" else 0.0)
            # Quantile gradient boosting models with fixed, predeclared levels.
            q_test = test_origins[np.isfinite(raw_y[test_origins])]
            q_predictions: dict[float, np.ndarray] = {}
            model_ids.add("GradientBoostingRegressor(loss=quantile, levels=0.05/0.50/0.95)")
            for q in (0.05, 0.50, 0.95):
                q_model = make_pipeline(
                    SimpleImputer(strategy="median"),
                    GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=40,
                                              max_depth=2, learning_rate=.05, random_state=seed),
                )
                q_model.fit(x.iloc[fit_rows], raw_y[fit_rows])
                q_predictions[q] = q_model.predict(x.iloc[q_test])
            for j, origin in enumerate(q_test):
                _append_prediction(prediction_rows, task="probabilistic", target_variant="raw_quantiles",
                                   horizon=horizon, fold=fold, origin_index=int(origin),
                                   feature_config="stable30", model="GradientBoostingQuantile",
                                   calibration="none", actual_raw_return=float(raw_y[origin]),
                                   quantile_05=float(q_predictions[.05][j]),
                                   quantile_50=float(q_predictions[.50][j]),
                                   quantile_95=float(q_predictions[.95][j]))

            # Training-derived volatility regime cuts applied only to this fold.
            regime_train = scale[fit_rows]
            thresholds = fit_volatility_regime_thresholds(regime_train)
            raw_stable = [r for r in prediction_rows if r["task"] == "return" and r["horizon"] == horizon
                          and r["fold"] == fold and r["feature_config"] == "stable30"
                          and r["model"] == "Ridge" and r["calibration"] == "none"
                          and r["target_variant"] == "raw"]
            raw_stable.sort(key=lambda r: r["origin_index"])
            ret_idx = np.asarray([r["origin_index"] for r in raw_stable], dtype=int)
            ret_actual = np.asarray([r["actual_raw_return"] for r in raw_stable], dtype=float)
            ret_pred = np.asarray([r["predicted_raw_return"] for r in raw_stable], dtype=float)
            ordered_regimes = apply_volatility_regimes(scale[ret_idx], thresholds)
            by_regime = return_metrics_by_regime(ret_actual, ret_pred, ordered_regimes,
                                                 historical_mean_forecast=float(np.mean(raw_y[fit_rows])))
            for row in by_regime.to_dict("records"):
                outer_task.append({"horizon": horizon, "fold": fold, **row})

    reference_predictions = [row for row in prediction_rows if row["task"] == "return"
                             and row["target_variant"] == "raw" and row["feature_config"] == "stable30"
                             and row["model"] == "Ridge" and row["calibration"] == "none"]
    raw_targets = {h: targets[f"raw_log_return_h{h}"].to_numpy(float) for h in horizons}
    for horizon, fold in sorted({(int(row["horizon"]), str(row["fold"])) for row in reference_predictions}):
        fold_rows = [row for row in reference_predictions if row["horizon"] == horizon and row["fold"] == fold]
        first_test = min(row["origin_index"] for row in fold_rows)
        training_candidates = np.arange(max(0, first_test - horizon), dtype=int)
        training_candidates = training_candidates[np.isfinite(raw_targets[horizon][training_candidates])]
        fit_mean = float(np.mean(raw_targets[horizon][training_candidates]))
        for row in fold_rows:
            _append_prediction(prediction_rows, task="return", target_variant="raw", horizon=horizon,
                               fold=fold, origin_index=row["origin_index"], feature_config="baseline",
                               model="zero_return", calibration="none",
                               actual_raw_return=row["actual_raw_return"], predicted_raw_return=0.0)
            _append_prediction(prediction_rows, task="return", target_variant="raw", horizon=horizon,
                               fold=fold, origin_index=row["origin_index"], feature_config="baseline",
                               model="historical_mean", calibration="none",
                               actual_raw_return=row["actual_raw_return"], predicted_raw_return=fit_mean)

    predictions = pd.DataFrame(prediction_rows)
    # Tables aggregate only within a task and keep incompatible target losses separate.
    ret = predictions[predictions.task.eq("return")].copy()
    comparison_rows = []
    calibration_rows = []
    dispersion_rows = []
    walk_rows = []
    for keys, group in ret.groupby(["horizon", "fold", "target_variant", "feature_config", "model", "calibration"], dropna=False):
        horizon, fold, target_variant, feature_config, model_name, calibration_name = keys
        metrics = return_forecast_metrics(
            group.actual_raw_return, group.predicted_raw_return,
            historical_mean_forecast=float(group.predicted_raw_return.iloc[0]) if model_name == "historical_mean" else None,
        )
        rec = {"horizon": int(horizon), "fold": fold, "target_variant": target_variant,
               "feature_config": feature_config, "model": model_name, "calibration": calibration_name,
               **metrics}
        comparison_rows.append(rec)
        walk_rows.append({"horizon": int(horizon), "fold": fold, "target_variant": target_variant,
                          "model": model_name, "feature_config": feature_config,
                          "calibration": calibration_name, **metrics})
        calibration_rows.append({k: rec[k] for k in (
            "horizon", "fold", "target_variant", "feature_config", "model", "calibration",
            "n", "calibration_intercept", "calibration_slope", "prediction_bias", "rmse",
        )})
        dispersion_rows.append({"horizon": int(horizon), "fold": fold, "target_variant": target_variant,
                                "feature_config": feature_config, "model": model_name,
                                "calibration": calibration_name, "n": metrics["n"],
                                "forecast_std": metrics["forecast_std"], "actual_std": metrics["actual_std"],
                                "dispersion_ratio": metrics["forecast_to_actual_dispersion_ratio"]})
    comparison = pd.DataFrame(comparison_rows)
    paired_comparison = _paired_comparison_table(predictions, seed=seed)
    calibration = pd.DataFrame(calibration_rows)
    dispersion = pd.DataFrame(dispersion_rows)
    walk_forward = pd.DataFrame(walk_rows)

    # Task-specific tables.
    direction_rows, reliability_rows = [], []
    direction_predictions = predictions[predictions.task.eq("direction")]
    for (horizon, fold, model_name), group in direction_predictions.groupby(["horizon", "fold", "model"]):
        metrics = classification_forecast_metrics(group.actual_direction, group.predicted_direction_probability)
        direction_rows.append({"horizon": int(horizon), "fold": fold, "model": model_name, **metrics})
        if model_name == "LogisticRegression" and len(group) >= 10:
            rel = classification_reliability(group.actual_direction, group.predicted_direction_probability,
                                             bins=min(10, max(2, len(group) // 5)))
            rel["horizon"], rel["fold"] = int(horizon), fold
            reliability_rows.extend(rel.to_dict("records"))
    direction_table = pd.DataFrame(direction_rows)
    reliability = pd.DataFrame(reliability_rows)
    volatility_rows = []
    vol_predictions = predictions[predictions.task.eq("volatility")]
    for (horizon, fold, model_name), group in vol_predictions.groupby(["horizon", "fold", "model"]):
        metrics = volatility_forecast_metrics(group.actual_realized_volatility, group.predicted_realized_volatility)
        volatility_rows.append({"horizon": int(horizon), "fold": fold, "model": model_name, **metrics})
    volatility_table = pd.DataFrame(volatility_rows)
    probabilistic_rows = []
    quant_predictions = predictions[predictions.task.eq("probabilistic")]
    for (horizon, fold), group in quant_predictions.groupby(["horizon", "fold"]):
        metrics = quantile_forecast_metrics(
            group.actual_raw_return,
            {0.05: group.quantile_05, 0.50: group.quantile_50, 0.95: group.quantile_95},
        )
        for row in metrics.to_dict("records"):
            probabilistic_rows.append({"horizon": int(horizon), "fold": fold, **row})
    probabilistic_table = pd.DataFrame(probabilistic_rows)
    regime_table = pd.DataFrame(outer_task)

    tables = {
        "target_distribution_summary": dist_summary,
        "target_autocorrelation": autocorr,
        "target_comparison": comparison,
        "paired_target_comparison": paired_comparison,
        "forecast_calibration": calibration,
        "prediction_dispersion": dispersion,
        "direction_classification_metrics": direction_table,
        "direction_reliability": reliability,
        "volatility_forecast_metrics": volatility_table,
        "probabilistic_forecast_metrics": probabilistic_table,
        "regime_performance": regime_table,
        "walk_forward_target_comparison": walk_forward,
        "prediction_outputs": predictions,
        "inner_model_selection": pd.DataFrame(selection_rows),
    }
    file_hashes: dict[str, str] = {}
    for name, table in tables.items():
        path = output / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.17g")
        file_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Retain any AutoGluon validation reliability table as a companion artifact.
    figure_files = _write_figures(output, tables, predictions)
    for path in figure_files:
        file_hashes[str(path.relative_to(output))] = hashlib.sha256(path.read_bytes()).hexdigest()

    config = {
        "synthetic_only": True, "seed": seed, "n_rows": n_rows, "boundary": boundary,
        "horizons": list(horizons), "feature_configs": {k: len(v) for k, v in feature_configs.items()},
        "ridge_alpha_candidates": [0.1, 10.0, 100.0], "calibrators": ["linear", "shrinkage", "variance_scaling"],
        "quantiles": [0.05, 0.50, 0.95], "autogluon_enabled": include_autogluon,
        "autogluon_time_limit_seconds": ag_time_limit_seconds,
        "folds": sorted(predictions.fold.dropna().unique().tolist()),
    }
    config_bytes = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    x_hash = hashlib.sha256(pd.util.hash_pandas_object(features, index=True).values.tobytes()
                            + np.asarray(close, dtype="<f8").tobytes()).hexdigest()
    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[1]
    code_files = (
        script_path,
        repo_root / "src/quant/models/target_research.py",
        repo_root / "src/quant/models/research_pipeline.py",
        repo_root / "src/quant/models/metrics.py",
    )
    eval_periods = []
    for (task, horizon, fold), group in predictions.groupby(["task", "horizon", "fold"]):
        eval_periods.append({"task": task, "horizon": int(horizon), "fold": fold,
                             "origin_start": int(group.origin_index.min()),
                             "origin_end_inclusive": int(group.origin_index.max()),
                             "n": int(group.origin_index.nunique())})
    manifest = {
        "classification": "SOFTWARE_VALIDATION_ONLY",
        "dataset_type": "deterministic_synthetic_market; not Gold observations",
        "dataset_fingerprint_sha256": x_hash,
        "configuration": config,
        "configuration_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "code_sha256": {str(path.relative_to(repo_root)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in code_files},
        "repository_head": __import__("subprocess").run(["git", "rev-parse", "HEAD"], capture_output=True,
                                                         text=True, check=True).stdout.strip(),
        "python_version": platform.python_version(),
        "package_versions": {name: importlib.metadata.version(name) for name in
                              ("numpy", "pandas", "scikit-learn", "autogluon")},
        "model_identifiers": sorted(model_ids),
        "sample_sizes": {"prediction_rows": len(predictions),
                         "unique_origins": int(predictions.origin_index.nunique()),
                         "regression_rows": int((predictions.task == "return").sum()),
                         "by_task": predictions.groupby("task").size().astype(int).to_dict()},
        "evaluation_periods": eval_periods,
        "temporal_protocol": {
            "boundary": boundary, "rule": "origin + horizon < boundary",
            "point_in_time_validation_performed": False,
            "source_timing_status": "SOURCE_TIMING_UNVERIFIED",
            "holdout_used": False,
        },
        "training_actions": {"autogluon": include_autogluon, "ridge": True,
                             "direction_logistic": True, "quantile_gradient_boosting": True},
        "figure_exports_each": ["PNG 300 DPI", "SVG", "PDF"],
        "files_sha256": file_hashes,
    }
    _write_report(output, manifest, comparison, calibration, paired_comparison, direction_table,
                  volatility_table, probabilistic_table)
    file_hashes["report.md"] = hashlib.sha256((output / "report.md").read_bytes()).hexdigest()
    manifest["files_sha256"] = file_hashes
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return {"output_dir": output, "manifest": manifest, "tables": tables,
            "figure_paths": figure_files}


def _write_report(
    output: Path,
    manifest: dict[str, Any],
    comparison: pd.DataFrame,
    calibration: pd.DataFrame,
    paired: pd.DataFrame,
    direction: pd.DataFrame,
    volatility: pd.DataFrame,
    probabilistic: pd.DataFrame,
) -> None:
    raw = comparison[comparison.target_variant.eq("raw")]
    lines = [
        "# Gold target research synthetic software demonstration",
        "",
        "**Classification: `SOFTWARE_VALIDATION_ONLY`.** Every input in this run was generated by the synthetic data generator. These results are not empirical Gold findings and do not answer whether any target improves real XAUUSD forecasts.",
        "",
        "Source availability timing remains `SOURCE_TIMING_UNVERIFIED`. No Point-in-Time Data Validation was performed. The synthetic evaluation obeyed `origin + horizon < 2064` and used no rows from the prior holdout.",
        "",
        f"Run rows: {manifest['sample_sizes']['prediction_rows']} prediction records across {manifest['sample_sizes']['unique_origins']} unique origins. Models recorded: {', '.join(manifest['model_identifiers'])}.",
        "",
        "## Synthetic return scores",
        "",
        "These scores only demonstrate that outputs are connected end to end. They must not be interpreted as performance estimates for Gold.",
        "",
        "| Horizon | Target | Model | Calibration | Mean RMSE | Mean MAE | Mean fold count |",
        "|---:|---|---|---|---:|---:|---:|",
    ]
    if len(raw):
        agg = raw.groupby(["horizon", "target_variant", "model", "calibration"], dropna=False).agg(
            mean_rmse=("rmse", "mean"), mean_mae=("mae", "mean"), fold_count=("fold", "nunique"),
        ).reset_index()
        for row in agg.itertuples(index=False):
            lines.append(f"| {row.horizon} | {row.target_variant} | {row.model} | {row.calibration} | {row.mean_rmse:.7g} | {row.mean_mae:.7g} | {row.fold_count} |")
    norm = comparison[(comparison.model == "Ridge") & (comparison.feature_config == "stable30") &
                      (comparison.calibration == "none")]
    lines += ["", "## Raw versus normalized return targets (synthetic only)", "",
              "| Horizon | Raw RMSE | Normalized then inverted RMSE |",
              "|---:|---:|---:|"]
    if len(norm):
        means = norm.groupby(["horizon", "target_variant"]).rmse.mean().unstack()
        for h, row in means.iterrows():
            lines.append(f"| {h} | {row.get('raw', float('nan')):.7g} | {row.get('volatility_normalized', float('nan')):.7g} |")
    cal = calibration[(calibration.model == "Ridge") & (calibration.feature_config == "stable30") &
                      (calibration.target_variant == "raw")]
    lines += ["", "## Return calibration (synthetic only)", "",
              "| Horizon | Calibration | Mean outer-fold RMSE |",
              "|---:|---|---:|"]
    if len(cal):
        for (h, method), group in cal.groupby(["horizon", "calibration"]):
            lines.append(f"| {h} | {method} | {group.rmse.mean():.7g} |")
    lines += ["", "## Paired uncertainty summaries (synthetic only)", "",
              f"Dependence-aware paired block-bootstrap comparisons recorded: {len(paired)}. P-values are Holm-adjusted within comparison family and horizon; these synthetic p-values carry no Gold inference.", ""]
    if len(paired):
        lines += ["| Horizon | Family | Candidate | Reference | Mean squared-error difference | 95% CI | Holm p |",
                  "|---:|---|---|---|---:|---|---:|"]
        for row in paired.head(24).itertuples(index=False):
            lines.append(f"| {row.horizon} | {row.comparison_family} | {row.model}/{row.target_variant}/{row.calibration} | {row.reference} | {row.mean_squared_error_difference:.7g} | [{row.ci_95_low:.7g}, {row.ci_95_high:.7g}] | {row.p_value_holm:.4g} |")
    lines += ["", "## Other task coverage", "",
              f"Direction metrics rows: {len(direction)}. Volatility metrics rows: {len(volatility)}. Probabilistic metric rows: {len(probabilistic)}.",
              "", "All listed CSVs and figure exports are synthetic integration artifacts. The run manifest contains input/configuration fingerprints, model IDs, fold periods, and SHA-256 hashes for generated tables, report, and figures.",
              ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-rows", type=int, default=2064)
    parser.add_argument("--boundary", type=int, default=2064)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--skip-autogluon", action="store_true")
    parser.add_argument("--autogluon-time-limit", type=int, default=5)
    args = parser.parse_args()
    run_synthetic_demo(args.output_dir, n_rows=args.n_rows, boundary=args.boundary,
                       seed=args.seed, include_autogluon=not args.skip_autogluon,
                       ag_time_limit_seconds=args.autogluon_time_limit)


if __name__ == "__main__":
    main()
