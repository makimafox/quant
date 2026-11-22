"""Figures for nested Gold forecasting research runs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save_figure(
    fig: plt.Figure, output: Path, date_prefix: str, name: str
) -> list[str]:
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
        values = targets.loc[
            targets.horizon.eq(h) & targets.target_kind.eq("raw_log_return"), "value"
        ].dropna()
        ax.hist(
            values, bins=50, density=True, histtype="step", linewidth=1.5, label=f"H{h}"
        )
    ax.set(
        title="Raw Return Target Distribution by Horizon",
        xlabel="Log return",
        ylabel="Density",
    )
    ax.legend()
    save(fig, "target_distribution_by_horizon")

    # 2. Target formulation comparison.
    formulation = targets.groupby(["horizon", "target_kind"], as_index=False).agg(
        target_std=("value", "std"),
        target_mean=("value", "mean"),
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    for kind, rows in formulation.groupby("target_kind"):
        ax.plot(rows.horizon, rows.target_std, marker="o", label=kind)
    ax.set(
        title="Target Formulation Dispersion",
        xlabel="Horizon",
        ylabel="Development target SD",
    )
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
        ax.plot(
            mean_rows.model, mean_rows.forecast_correlation, marker="o", label=label
        )
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set(
        title="Forecast Correlation by Model",
        ylabel="Pearson correlation",
        xlabel="Model",
    )
    ax.legend()
    save(fig, "forecast_correlation")

    # 5. Prediction compression.
    fig, ax = plt.subplots(figsize=(9, 5))
    compression = returns.groupby(
        ["model", "feature_set"], as_index=False
    ).dispersion_ratio.mean()
    for label, rows in compression.groupby("feature_set"):
        ax.plot(rows.model, rows.dispersion_ratio, marker="o", label=label)
    ax.axhline(1, color="black", linewidth=0.7)
    ax.set(
        title="Forecast Dispersion Ratio",
        ylabel="Prediction SD / actual SD",
        xlabel="Model",
    )
    ax.legend()
    save(fig, "prediction_compression")

    # 6. Calibration before and after.
    calibration = predictions.loc[
        predictions.task.eq("raw_return")
        & predictions.calibration_method.isin(["uncalibrated", "linear"])
    ]
    fig, ax = plt.subplots(figsize=(7, 6))
    for method, rows in calibration.groupby("calibration_method"):
        if len(rows) > 20:
            ax.scatter(rows.predicted, rows.actual, s=8, alpha=0.25, label=method)
    bounds = np.nanquantile(
        np.r_[
            calibration.actual.to_numpy(float), calibration.predicted.to_numpy(float)
        ],
        [0.01, 0.99],
    )
    ax.plot(bounds, bounds, color="black", linestyle="--")
    ax.set(
        title="Return Calibration Before and After",
        xlabel="Predicted return",
        ylabel="Actual return",
    )
    ax.legend()
    save(fig, "calibration_before_after")

    # 7. Direction reliability.
    fig, ax = plt.subplots(figsize=(6, 6))
    direction = predictions.loc[
        predictions.task.eq("direction") & predictions.calibration_method.eq("platt")
    ]
    bins = (
        direction.groupby(
            pd.cut(direction.predicted, bins=np.linspace(0, 1, 11)), observed=False
        )
        .agg(
            mean_probability=("predicted", "mean"),
            observed_rate=("actual", "mean"),
        )
        .dropna()
    )
    ax.plot([0, 1], [0, 1], color="black", linestyle="--")
    ax.plot(bins.mean_probability, bins.observed_rate, marker="o")
    ax.set(
        title="Directional Probability Reliability",
        xlabel="Mean predicted probability",
        ylabel="Observed positive rate",
    )
    save(fig, "direction_classification_reliability")

    # 8. Volatility model versus baselines.
    fig, ax = plt.subplots(figsize=(10, 5))
    vol = (
        volatility_metrics.groupby("model", as_index=False)
        .qlike.mean()
        .sort_values("model")
    )
    ax.bar(vol.model, vol.qlike)
    ax.set(
        title="Future Volatility Forecast Comparison", ylabel="QLIKE", xlabel="Model"
    )
    ax.tick_params(axis="x", rotation=25)
    save(fig, "volatility_forecast_comparison")

    # 9. Quantile coverage.
    fig, ax = plt.subplots(figsize=(8, 5))
    if not quantile_metrics.empty:
        rows = quantile_metrics.groupby("quantile", as_index=False).pinball_loss.mean()
        ax.plot(
            rows["quantile"], rows["pinball_loss"], marker="o", label="Pinball loss"
        )
        ax.set(
            title="Quantile Forecast Loss and Coverage",
            xlabel="Forecast quantile",
            ylabel="Mean pinball loss",
        )
        ax.legend()
    save(fig, "quantile_forecast_coverage")

    # 10. Model comparison across walk-forward folds.
    fig, ax = plt.subplots(figsize=(10, 5))
    raw = forecast_metrics.loc[forecast_metrics.task.eq("raw_return")]
    for model, rows in raw.groupby("model"):
        ax.plot(rows.fold, rows.rmse, marker="o", label=model)
    ax.set(
        title="Return RMSE Across Walk-forward Folds",
        ylabel="RMSE",
        xlabel="Outer fold",
    )
    ax.legend()
    save(fig, "model_comparison_walk_forward_folds")

    # 11. Trading equity curves.
    fig, ax = plt.subplots(figsize=(10, 5))
    for curve in equity_curves:
        if len(curve):
            ax.plot(
                curve.date, curve.equity, alpha=0.7, label=str(curve.strategy.iloc[0])
            )
    ax.set(
        title="Trading Equity Curves",
        ylabel="Equity (start=1)",
        xlabel="Observation date",
    )
    ax.legend(fontsize=7, ncol=2)
    save(fig, "trading_equity_curves")

    # 12. Drawdown comparison.
    fig, ax = plt.subplots(figsize=(10, 4))
    for curve in equity_curves:
        if len(curve):
            equity = curve.equity.to_numpy(float)
            drawdown = equity / np.maximum.accumulate(equity) - 1
            ax.plot(curve.date, drawdown, alpha=0.7, label=str(curve.strategy.iloc[0]))
    ax.set(
        title="Trading Drawdown Comparison",
        ylabel="Drawdown",
        xlabel="Observation date",
    )
    ax.legend(fontsize=7, ncol=2)
    save(fig, "drawdown_comparison")

    # 13. Return and risk comparison.
    fig, ax = plt.subplots(figsize=(8, 6))
    if not backtest_metrics.empty:
        ax.scatter(backtest_metrics.net_return, backtest_metrics.maximum_drawdown)
        for row in backtest_metrics.itertuples():
            ax.annotate(
                str(row.strategy), (row.net_return, row.maximum_drawdown), fontsize=6
            )
    ax.set(
        title="Trading Return and Risk", xlabel="Net return", ylabel="Maximum drawdown"
    )
    save(fig, "return_and_risk_comparison")

    # 14. Return performance by training-defined volatility regime.
    fig, ax = plt.subplots(figsize=(9, 5))
    if not regime_metrics.empty:
        for model, rows in regime_metrics.groupby("model"):
            ax.plot(rows.regime, rows.rmse, marker="o", label=model)
    ax.set(
        title="Forecast RMSE by Market Regime",
        xlabel="Ex-ante volatility regime",
        ylabel="RMSE",
    )
    ax.legend(fontsize=7)
    save(fig, "forecast_performance_by_market_regime")
    return figure_files
