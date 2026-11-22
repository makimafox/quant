"""Markdown and figure artifacts for Gold research runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _write_report(
    output: Path,
    summary: dict[str, Any],
    forecast: pd.DataFrame,
    trading: pd.DataFrame,
    predictions: pd.DataFrame,
    curves: dict[str, pd.DataFrame],
) -> None:
    lines = [
        "# Gold return and trading research",
        "",
        f"Classification: **{summary['research_classification']}**",
        "",
        "Status: **exploratory; source timing unverified; not validated for trading**.",
        "",
        "## Forecasting results",
        "",
        forecast.to_markdown(index=False) if len(forecast) else "No forecasting rows.",
        "",
        "## Trading results",
        "",
        trading.to_markdown(index=False) if len(trading) else "No trading rows.",
        "",
        "## Assumptions and limitations",
        "",
        *[f"- {text}" for text in summary["limitations"]],
        "",
        "## Answers to the research questions",
        "",
        *[
            f"- **{question.replace('_', ' ').title()}:** {answer}"
            for question, answer in summary.get("research_questions", {}).items()
        ],
        "",
        "## Generated figures",
        "",
        *[
            f"- [{name}]({name})"
            for name in (
                "equity_and_drawdown.png",
                "strategy_returns_rolling_sharpe.png",
                "monthly_return_heatmap.png",
                "trade_pnl_distribution.png",
                "forecast_scatter_h1.png",
                "forecast_scatter_h5.png",
                "forecast_scatter_h20.png",
                "cost_sensitivity.png",
                "threshold_sensitivity.png",
                "feature_group_ablation.png",
                "forecast_error_by_horizon.png",
            )
            if (output / name).exists()
        ],
        "",
        "Execution and cost assumptions are recorded in research_report.json. The holdout is exploratory, and no profitability claim is made.",
        "",
        "## Detailed output files",
        "",
        *[
            f"- [{name}]({name})"
            for name in (
                "predictions.csv",
                "forecast_metrics.csv",
                "trading_metrics.csv",
                "feature_group_comparison.csv",
                "cost_sensitivity.csv",
                "threshold_sensitivity.csv",
                "benchmark_inference.csv",
                "trading_by_calendar_year.csv",
                "trading_by_volatility_regime.csv",
                "long_short_attribution.csv",
                "trades.csv",
                "equity_curves.csv",
                "model_metadata.json",
                "manifest.json",
            )
            if (output / name).exists()
        ],
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for horizon in sorted(predictions.horizon.unique()):
        selected = predictions[
            (predictions.horizon == horizon)
            & predictions.fold.eq("exploratory_holdout")
            & predictions.model.eq("autogluon")
        ]
        if selected.empty:
            selected = predictions[
                (predictions.horizon == horizon)
                & predictions.fold.eq("exploratory_holdout")
                & predictions.model.eq("ridge")
                & predictions.feature_group.eq("all_features")
            ]
        if selected.empty:
            continue
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.scatter(
            selected.actual_log_return, selected.predicted_log_return, s=8, alpha=0.5
        )
        limits = [
            min(selected.actual_log_return.min(), selected.predicted_log_return.min()),
            max(selected.actual_log_return.max(), selected.predicted_log_return.max()),
        ]
        ax.plot(limits, limits, color="black", linewidth=1)
        ax.set(
            title=f"H={horizon}: predicted vs actual log return (exploratory holdout)",
            xlabel="Actual log return",
            ylabel="Predicted log return",
        )
        fig.tight_layout()
        fig.savefig(output / f"forecast_scatter_h{horizon}.png", dpi=150)
        plt.close(fig)


def _write_return_visuals(output: Path, curves: dict[str, pd.DataFrame]) -> None:
    """Create monthly returns, rolling Sharpe, and trade-P&L diagnostic plots."""
    preferred = [
        frame
        for frame in curves.values()
        if frame.segment.iloc[0] == "exploratory_holdout"
        and (
            (
                frame.model.iloc[0] in {"ridge", "autogluon"}
                and frame.feature_group.iloc[0] == "all_features"
            )
            or frame.model.iloc[0] == "buy_and_hold_gold"
        )
    ]
    if not preferred:
        return
    monthly_records = []
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for frame in preferred:
        clean = frame.loc[:, ["date", "equity"]].copy()
        clean["date"] = pd.to_datetime(clean.date)
        clean = clean.dropna().sort_values("date").set_index("date")
        clean["return"] = clean.equity.pct_change(fill_method=None)
        monthly = clean["equity"].resample("ME").last().pct_change(fill_method=None)
        if len(monthly):
            monthly.iloc[0] = clean.equity.iloc[0] - 1.0
        label = f"{frame.model.iloc[0]} H{frame.horizon.iloc[0]}"
        for stamp, value in monthly.dropna().items():
            monthly_records.append(
                {
                    "strategy": label,
                    "year": stamp.year,
                    "month": stamp.month,
                    "return": float(value),
                }
            )
        daily = clean["return"].dropna()
        rolling_mean = daily.rolling(63, min_periods=20).mean()
        rolling_std = daily.rolling(63, min_periods=20).std(ddof=1)
        axes[0].plot(clean.index, clean.equity, label=label)
        axes[1].plot(
            daily.index, rolling_mean / rolling_std * np.sqrt(252), label=label
        )
    axes[0].set_ylabel("Equity (start=1)")
    axes[0].legend(ncol=2)
    axes[1].set_ylabel("63 observation rolling Sharpe")
    axes[1].legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output / "strategy_returns_rolling_sharpe.png", dpi=150)
    plt.close(fig)

    monthly_frame = pd.DataFrame(monthly_records)
    if len(monthly_frame):
        monthly_frame.to_csv(output / "monthly_returns.csv", index=False)
        pivot = monthly_frame.pivot_table(
            index="year", columns="month", values="return", aggfunc="mean"
        )
        fig, ax = plt.subplots(figsize=(11, max(3, len(pivot) * 0.5)))
        matrix = pivot.reindex(columns=range(1, 13)).to_numpy(float)
        image = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=-0.15, vmax=0.15)
        ax.set_xticks(
            range(12),
            labels=[
                "Jan",
                "Feb",
                "Mar",
                "Apr",
                "May",
                "Jun",
                "Jul",
                "Aug",
                "Sep",
                "Oct",
                "Nov",
                "Dec",
            ],
        )
        ax.set_yticks(range(len(pivot.index)), labels=pivot.index.astype(str))
        ax.set_title("Monthly strategy returns (exploratory holdout)")
        fig.colorbar(image, ax=ax, label="Monthly return")
        fig.tight_layout()
        fig.savefig(output / "monthly_return_heatmap.png", dpi=150)
        plt.close(fig)
    trade_path = output / "trades.csv"
    if trade_path.exists():
        trades = pd.read_csv(trade_path)
        if "net_return_on_entry_equity" in trades and len(trades):
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(
                trades.net_return_on_entry_equity, bins=40, color="#587ca3", alpha=0.85
            )
            ax.axvline(0, color="black", linewidth=1)
            ax.set(
                title="Trade P&L distribution after configured costs",
                xlabel="Net return on entry equity",
                ylabel="Trades",
            )
            fig.tight_layout()
            fig.savefig(output / "trade_pnl_distribution.png", dpi=150)
            plt.close(fig)
    for filename, value_column, x_column, title, output_name in (
        (
            "cost_sensitivity.csv",
            "net_cumulative_return",
            "cost_bps_per_side",
            "Transaction-cost sensitivity",
            "cost_sensitivity.png",
        ),
        (
            "threshold_sensitivity.csv",
            "net_cumulative_return",
            "threshold_arithmetic_return",
            "Signal-threshold sensitivity",
            "threshold_sensitivity.png",
        ),
    ):
        source = output / filename
        if source.exists():
            frame = pd.read_csv(source)
            if len(frame):
                fig, ax = plt.subplots(figsize=(9, 4))
                for (model, group, horizon), rows in frame.groupby(
                    ["model", "feature_group", "horizon"]
                ):
                    ax.plot(
                        rows[x_column],
                        rows[value_column],
                        marker="o",
                        label=f"{model} {group} H{horizon}",
                    )
                ax.axhline(0, color="black", linewidth=0.8)
                ax.set(
                    title=title,
                    xlabel=x_column.replace("_", " "),
                    ylabel="Net cumulative return",
                )
                ax.legend(fontsize=7, ncol=2)
                fig.tight_layout()
                fig.savefig(output / output_name, dpi=150)
                plt.close(fig)

    ablation_path = output / "feature_group_comparison.csv"
    if ablation_path.exists():
        ablation = pd.read_csv(ablation_path)
        if len(ablation):
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for horizon, rows in ablation.groupby("horizon"):
                axes[0].plot(
                    rows.feature_group,
                    rows.return_rmse,
                    marker="o",
                    label=f"H{horizon}",
                )
                axes[1].plot(
                    rows.feature_group,
                    rows.net_cumulative_return,
                    marker="o",
                    label=f"H{horizon}",
                )
            axes[0].set_ylabel("Return RMSE")
            axes[1].set_ylabel("Net cumulative return")
            axes[1].axhline(0, color="black", linewidth=0.8)
            for ax in axes:
                ax.tick_params(axis="x", rotation=35)
                ax.legend()
            fig.suptitle("Ridge feature-group ablation (exploratory holdout)")
            fig.tight_layout()
            fig.savefig(output / "feature_group_ablation.png", dpi=150)
            plt.close(fig)

    metrics_path = output / "forecast_metrics.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        metrics = metrics[metrics.fold.eq("exploratory_holdout")]
        if len(metrics):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for (model, group), rows in metrics.groupby(["model", "feature_group"]):
                label = f"{model}:{group}"
                axes[0].plot(rows.horizon, rows.return_mae, marker="o", label=label)
                axes[1].plot(
                    rows.horizon, rows.directional_accuracy, marker="o", label=label
                )
            axes[0].set_ylabel("Return MAE")
            axes[1].set_ylabel("Directional accuracy")
            for ax in axes:
                ax.set_xlabel("Forecast horizon (Gold observations)")
                ax.legend(fontsize=6, ncol=2)
            fig.tight_layout()
            fig.savefig(output / "forecast_error_by_horizon.png", dpi=150)
            plt.close(fig)
    if curves:
        frame = pd.concat(curves.values(), ignore_index=True)
        chosen = frame[
            (frame.segment == "exploratory_holdout")
            & frame.model.isin(["ridge", "autogluon"])
            & frame.feature_group.eq("all_features")
        ]
        if len(chosen):
            fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
            for (horizon, model), group in chosen.groupby(["horizon", "model"]):
                group = group.sort_values("date")
                axes[0].plot(group.date, group.equity, label=f"{model} H{horizon}")
                eq = group.equity.to_numpy(float)
                valid = np.isfinite(eq)
                peak = np.maximum.accumulate(np.where(valid, eq, np.nan))
                axes[1].plot(group.date, eq / peak - 1, label=f"{model} H{horizon}")
            axes[0].set_ylabel("Equity (start=1)")
            axes[0].legend(ncol=2)
            axes[1].set_ylabel("Drawdown")
            axes[1].legend(ncol=2)
            fig.tight_layout()
            fig.savefig(output / "equity_and_drawdown.png", dpi=150)
            plt.close(fig)
