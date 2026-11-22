"""Descriptive cross-asset and seasonal analyses for local-file EDA."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant.eda.volatility import _safe_float

if TYPE_CHECKING:
    from quant.eda.pipeline import EDAConfig


def build_cross_asset_analysis(
    config: EDAConfig, path: Path, save_figure: Any
) -> tuple[dict[str, Any], list[str], list[dict[str, str]]]:
    """Descriptive same-label return relationships; not an availability-aware feature join."""
    if not config.asset_column:
        return (
            {},
            [],
            [
                {
                    "analysis": "cross_asset_relationships",
                    "reason": "asset column was not configured",
                }
            ],
        )
    raw = pd.read_csv(config.input_path)
    required = {config.asset_column, config.date_column, config.value_column}
    if not required.issubset(raw.columns):
        return (
            {},
            [],
            [
                {
                    "analysis": "cross_asset_relationships",
                    "reason": "input lacks asset/date/value columns",
                }
            ],
        )
    raw = raw[[config.asset_column, config.date_column, config.value_column]].copy()
    raw["timestamp"] = pd.to_datetime(
        raw[config.date_column], errors="coerce", utc=True
    )
    raw["close"] = pd.to_numeric(raw[config.value_column], errors="coerce")
    raw = raw.dropna(subset=[config.asset_column, "timestamp", "close"])
    raw = raw.loc[raw["close"] > 0]
    duplicated = raw.duplicated([config.asset_column, "timestamp"])
    if duplicated.any():
        return (
            {},
            [],
            [
                {
                    "analysis": "cross_asset_relationships",
                    "reason": "duplicate asset/timestamp keys in panel",
                }
            ],
        )
    raw = raw.sort_values([config.asset_column, "timestamp"])
    raw["log_return"] = raw.groupby(config.asset_column, sort=False)["close"].transform(
        lambda s: np.log(s / s.shift(1))
    )
    panel = raw.pivot(
        index="timestamp", columns=config.asset_column, values="log_return"
    )
    primary = config.asset
    if primary not in panel.columns or len(panel.columns) < 2:
        return (
            {},
            [],
            [
                {
                    "analysis": "cross_asset_relationships",
                    "reason": "at least two assets including the selected primary are required",
                }
            ],
        )
    corr = panel.corr(min_periods=20)
    records = []
    for other in panel.columns:
        if other == primary:
            continue
        paired = panel[[primary, other]].dropna()
        records.append(
            {
                "primary_asset": primary,
                "other_asset": str(other),
                "same_label_return_correlation": _safe_float(
                    paired[primary].corr(paired[other])
                ),
                "paired_observations": int(len(paired)),
                "timing_status": "descriptive_same_date_label_only_availability_unverified",
            }
        )
    csv_path = path / "asset_return_correlations.csv"
    pd.DataFrame(records).to_csv(csv_path, index=False)
    generated = []
    skipped = []
    if not corr.empty:
        fig, ax = plt.subplots(figsize=(7, 6))
        matrix = corr.to_numpy(dtype=float)
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(
            np.arange(len(corr.columns)),
            labels=[str(x) for x in corr.columns],
            rotation=45,
            ha="right",
        )
        ax.set_yticks(np.arange(len(corr.index)), labels=[str(x) for x in corr.index])
        ax.set_title("Same date-label native return correlations")
        fig.colorbar(image, ax=ax, label="Pearson correlation")
        fig.tight_layout()
        if save_figure(fig, path, "asset_return_correlation_heatmap.png", skipped):
            generated.append("asset_return_correlation_heatmap.png")
    else:
        skipped.append(
            {
                "analysis": "asset_return_correlation_heatmap.png",
                "reason": "no asset pairs met the minimum overlap",
            }
        )
    rolling_series = {}
    for other in panel.columns:
        if other == primary:
            continue
        pair = panel[[primary, other]].dropna()
        if len(pair) >= 20:
            rolling_series[str(other)] = (
                pair[primary].rolling(60, min_periods=20).corr(pair[other])
            )
    if rolling_series:
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, values in rolling_series.items():
            ax.plot(values.index, values, label=name)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_ylim(-1, 1)
        ax.set_title(
            "Rolling same-label native return correlations (60 paired observations)"
        )
        ax.set_ylabel("Pearson correlation")
        ax.set_xlabel("Date label; session availability unverified")
        ax.legend()
        fig.tight_layout()
        if save_figure(fig, path, "rolling_cross_asset_correlations.png", skipped):
            generated.append("rolling_cross_asset_correlations.png")
    else:
        skipped.append(
            {
                "analysis": "rolling_cross_asset_correlations.png",
                "reason": "fewer than 20 paired observations",
            }
        )
    result = {
        "assets": [str(name) for name in panel.columns],
        "pairwise_same_label_correlations": records,
        "interpretation": "Descriptive date-label alignment only; session clocks and historical availability are not authenticated.",
    }
    return result, generated, skipped


def _seasonality_diagnostics(frame: pd.DataFrame, returns: pd.Series) -> dict[str, Any]:
    """Summarize return distributions by date-label weekday and month, without inference."""
    observed = pd.DataFrame(
        {"timestamp": frame["timestamp"], "log_return": returns}
    ).dropna()

    def grouped(column: str, labels: list[str]) -> list[dict[str, Any]]:
        summary = observed.groupby(column, observed=True)["log_return"].agg(
            observations="count",
            mean="mean",
            median="median",
            std="std",
            positive_fraction=lambda values: values.gt(0).mean(),
        )
        return [
            {
                "label": label,
                "observations": int(summary.loc[label, "observations"])
                if label in summary.index
                else 0,
                "mean": _safe_float(summary.loc[label, "mean"])
                if label in summary.index
                else None,
                "median": _safe_float(summary.loc[label, "median"])
                if label in summary.index
                else None,
                "std": _safe_float(summary.loc[label, "std"])
                if label in summary.index
                else None,
                "positive_fraction": _safe_float(
                    summary.loc[label, "positive_fraction"]
                )
                if label in summary.index
                else None,
            }
            for label in labels
        ]

    observed["weekday"] = observed["timestamp"].dt.day_name()
    observed["month"] = observed["timestamp"].dt.month.astype(str)
    return {
        "status": "completed" if not observed.empty else "skipped",
        "return_definition": "log(close[t] / close[t-1]) on native selected-asset observations",
        "weekday": grouped(
            "weekday",
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ],
        ),
        "month": grouped("month", [str(month) for month in range(1, 13)]),
        "interpretation": "Descriptive grouping by UTC-normalized source date label only. No exchange calendar, session timezone, release availability, seasonal adjustment, serial-dependence correction, or multiple-comparison inference is applied.",
    }
