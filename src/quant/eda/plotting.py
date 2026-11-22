"""Headless figures for the local-file EDA pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


class PlotConfig(Protocol):
    asset: str | None


def _save_figure(
    fig: Any, path: Path, filename: str, skipped: list[dict[str, str]]
) -> bool:
    try:
        fig.savefig(path / filename, dpi=140)
    except Exception as exc:
        skipped.append(
            {
                "analysis": filename,
                "reason": f"figure save failed: {type(exc).__name__}: {exc}",
            }
        )
        return False
    finally:
        plt.close(fig)
    return True


def _plot(
    figures: dict[str, Any],
    path: Path,
    skipped: list[dict[str, str]],
    filename: str,
    title: str,
) -> None:
    try:
        fig, ax = plt.subplots(figsize=(9, 5))
        figures[filename](ax)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path / filename, dpi=140)
        plt.close(fig)
    except Exception as exc:
        plt.close("all")
        skipped.append({"analysis": filename, "reason": str(exc)})


def _make_figures(
    frame: pd.DataFrame,
    returns: pd.Series,
    config: PlotConfig,
    path: Path,
    *,
    plotter: Any = _plot,
) -> tuple[list[str], list[dict[str, str]]]:
    generated: list[str] = []
    skipped: list[dict[str, str]] = []

    def save(name: str, title: str, draw: Any, xlabel: str, ylabel: str) -> None:
        before = (path / name).exists()

        def labelled(ax: Any) -> None:
            draw(ax)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)

        plotter({name: labelled}, path, skipped, name, title)
        if (path / name).exists() and not before:
            generated.append(name)

    asset_label = config.asset or "selected asset"
    save(
        "close_series.png",
        f"{asset_label} close series (native observations)",
        lambda ax: ax.plot(frame["timestamp"], frame["close"]),
        "Date label (normalized to UTC)",
        "Close price (source unit unverified)",
    )
    if returns.notna().sum() >= 2:
        save(
            "returns_distribution.png",
            f"{asset_label} log return distribution",
            lambda ax: ax.hist(returns.dropna(), bins=60, density=True, alpha=0.8),
            "Log return (decimal)",
            "Density",
        )
    else:
        skipped.append(
            {
                "analysis": "returns_distribution.png",
                "reason": "fewer than two valid returns",
            }
        )
    if returns.notna().sum() >= 8:
        theoretical, observed = stats.probplot(returns.dropna(), dist="norm", fit=False)
        slope, intercept, _ = stats.probplot(returns.dropna(), dist="norm", fit=True)[1]
        save(
            "returns_qq.png",
            f"{asset_label} log returns versus normal quantiles",
            lambda ax: (
                ax.scatter(theoretical, observed, s=10, alpha=0.6),
                ax.plot(
                    theoretical,
                    intercept + slope * np.asarray(theoretical),
                    color="red",
                ),
            ),
            "Theoretical normal quantile",
            "Observed log return (decimal)",
        )
    else:
        skipped.append(
            {"analysis": "returns_qq.png", "reason": "fewer than eight valid returns"}
        )
    if returns.notna().sum() >= config.rolling_window:
        rolling = returns.rolling(
            config.rolling_window, min_periods=config.rolling_window
        ).std()
        save(
            "rolling_volatility.png",
            f"{asset_label} rolling return volatility ({config.rolling_window} native observations)",
            lambda ax: ax.plot(frame["timestamp"], rolling),
            "Date label (normalized to UTC)",
            "Std. dev. of log returns (decimal)",
        )
    else:
        skipped.append(
            {
                "analysis": "rolling_volatility.png",
                "reason": f"fewer than {config.rolling_window} returns",
            }
        )
    regime_volatility = returns.shift(1).rolling(20, min_periods=20).std(ddof=1)
    regime_threshold = (
        regime_volatility.shift(1).rolling(252, min_periods=60).quantile(0.75)
    )
    if regime_threshold.notna().any():

        def draw_regimes(ax: Any) -> None:
            ax.plot(
                frame["timestamp"], regime_volatility, label="20-observation volatility"
            )
            ax.plot(
                frame["timestamp"],
                regime_threshold,
                label="prior 252-observation 75th percentile",
            )
            ax.fill_between(
                frame["timestamp"],
                regime_volatility,
                regime_threshold,
                where=regime_volatility.gt(regime_threshold),
                alpha=0.2,
                label="high-volatility state",
            )
            ax.legend()

        save(
            "volatility_regimes.png",
            f"{asset_label} past-only volatility states",
            draw_regimes,
            "Date label (normalized to UTC)",
            "Std. dev. of log returns (decimal)",
        )
    else:
        skipped.append(
            {
                "analysis": "volatility_regimes.png",
                "reason": "at least 60 prior rolling-volatility observations are required",
            }
        )
    clean = returns.dropna().to_numpy(dtype=float)
    if len(clean) >= 3:
        max_lag = min(40, len(clean) - 1)
        centered = clean - clean.mean()
        denom = float(np.dot(centered, centered))
        acf = [
            float(np.dot(centered[:-lag], centered[lag:]) / denom) if denom else np.nan
            for lag in range(1, max_lag + 1)
        ]
        save(
            "acf_returns.png",
            f"{asset_label} return autocorrelation",
            lambda ax: ax.bar(np.arange(1, max_lag + 1), acf),
            "Lag (native observations)",
            "Autocorrelation",
        )
    else:
        skipped.append(
            {"analysis": "acf_returns.png", "reason": "fewer than three returns"}
        )
    try:
        from statsmodels.tsa.stattools import pacf

        max_pacf_lag = min(40, len(clean) // 2 - 1)
        if max_pacf_lag >= 1:
            partial = pacf(clean, nlags=max_pacf_lag, method="ywm")
            save(
                "pacf_returns.png",
                f"{asset_label} return partial autocorrelation",
                lambda ax: ax.bar(np.arange(1, max_pacf_lag + 1), partial[1:]),
                "Lag (native observations)",
                "Partial autocorrelation",
            )
        else:
            skipped.append(
                {
                    "analysis": "pacf_returns.png",
                    "reason": "at least four returns are required",
                }
            )
    except ImportError:
        skipped.append(
            {"analysis": "pacf_returns.png", "reason": "statsmodels is not installed"}
        )
    if len(clean):
        wealth = np.exp(pd.Series(clean).cumsum())
        drawdown = wealth / wealth.cummax() - 1
        save(
            "drawdown.png",
            f"{asset_label} cumulative log-return drawdown",
            lambda ax: ax.plot(
                frame["timestamp"].iloc[1 : 1 + len(drawdown)], drawdown
            ),
            "Date label (normalized to UTC)",
            "Drawdown from cumulative-return peak",
        )
    return generated, skipped
