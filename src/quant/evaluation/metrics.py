"""Forecast and portfolio metrics with dependence-aware uncertainty summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd


def forecasting_metrics(
    actual: np.ndarray, predicted: np.ndarray
) -> dict[str, float | int]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if (
        actual.ndim != 1
        or actual.shape != predicted.shape
        or len(actual) == 0
        or not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
    ):
        raise ValueError("forecast metrics require aligned, non-empty finite vectors")
    error = predicted - actual
    return {
        "n": int(len(actual)),
        "return_mae": float(np.mean(np.abs(error))),
        "return_rmse": float(np.sqrt(np.mean(error**2))),
        "prediction_bias": float(np.mean(error)),
        "directional_accuracy": (
            float(
                np.mean(
                    np.sign(actual[predicted != 0])
                    == np.sign(predicted[predicted != 0])
                )
            )
            if np.any(predicted != 0)
            else None
        ),
    }


def block_bootstrap_mean_ci(
    values: np.ndarray,
    *,
    replicates: int = 1000,
    seed: int = 1729,
) -> dict[str, float | int | str]:
    """Circular moving-block bootstrap CI for the mean of dependent returns."""
    sample = np.asarray(values, dtype=float)
    if (
        sample.ndim != 1
        or len(sample) < 2
        or not np.isfinite(sample).all()
        or replicates < 100
    ):
        raise ValueError(
            "bootstrap requires >=2 finite observations and >=100 replicates"
        )
    block = max(1, int(np.ceil(len(sample) ** (1.0 / 3.0))))
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        0, len(sample), size=(replicates, int(np.ceil(len(sample) / block)))
    )
    offsets = np.arange(block)
    draws = sample[(starts[..., None] + offsets) % len(sample)].reshape(replicates, -1)[
        :, : len(sample)
    ]
    low, high = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return {
        "method": "circular_moving_block_bootstrap",
        "block_length": block,
        "replicates": replicates,
        "mean": float(sample.mean()),
        "ci_95_low": float(low),
        "ci_95_high": float(high),
    }


def block_bootstrap_mean_test(
    differences: np.ndarray,
    *,
    replicates: int = 1000,
    seed: int = 1729,
) -> dict[str, float | int | str]:
    """Two-sided centered circular block-bootstrap test of zero mean difference."""
    sample = np.asarray(differences, dtype=float)
    if (
        sample.ndim != 1
        or len(sample) < 2
        or not np.isfinite(sample).all()
        or replicates < 100
    ):
        raise ValueError(
            "bootstrap test requires >=2 finite observations and >=100 replicates"
        )
    block = max(1, int(np.ceil(len(sample) ** (1.0 / 3.0))))
    rng = np.random.default_rng(seed)
    count = int(np.ceil(len(sample) / block))
    starts = rng.integers(0, len(sample), size=(replicates, count))
    draws = sample[(starts[..., None] + np.arange(block)) % len(sample)].reshape(
        replicates, -1
    )[:, : len(sample)]
    centered = draws - sample.mean()
    observed = abs(float(sample.mean()))
    p_value = float(
        (1 + np.sum(np.abs(centered.mean(axis=1)) >= observed)) / (replicates + 1)
    )
    low, high = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return {
        "method": "centered_circular_moving_block_bootstrap",
        "block_length": block,
        "replicates": replicates,
        "mean_difference": float(sample.mean()),
        "ci_95_low": float(low),
        "ci_95_high": float(high),
        "p_value_unadjusted": p_value,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment for a family of finite p-values."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p_values must be a finite vector in [0, 1]")
    order = np.argsort(p, kind="stable")
    sorted_adjusted = np.minimum(
        1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    )
    adjusted = np.empty(len(p), dtype=float)
    adjusted[order] = sorted_adjusted
    return adjusted.tolist()


def trading_metrics(
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    annualization_periods: int | None = None,
) -> dict[str, float | int | None | str]:
    equity_series = pd.to_numeric(equity_curve["equity"], errors="coerce").dropna()
    equity = equity_series.to_numpy(float)
    if not len(equity) or not np.isfinite(equity).all() or (equity < 0).any():
        raise ValueError("equity curve must contain finite non-negative equity")
    returns = np.diff(np.r_[1.0, equity])
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    wins = (
        trades["net_return_on_entry_equity"] > 0
        if len(trades)
        else pd.Series(dtype=bool)
    )
    pnl = (
        trades["net_return_on_entry_equity"].to_numpy(float)
        if len(trades)
        else np.array([])
    )
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    top_trade_share = (
        float(np.sort(pnl[pnl > 0])[-5:].sum() / gains) if gains > 0 else None
    )
    sharpe = sortino = annual_return = calmar = None
    annualization_label = "not reported: no frequency assumption supplied"
    if annualization_periods is not None:
        if isinstance(annualization_periods, bool) or annualization_periods < 1:
            raise ValueError("annualization_periods must be a positive integer")
        annualization_label = (
            f"{annualization_periods} observed Gold rows per year (assumption)"
        )
        if len(returns) >= 2 and returns.std(ddof=1) > 0:
            sharpe = float(
                returns.mean() / returns.std(ddof=1) * np.sqrt(annualization_periods)
            )
        downside_deviation = (
            float(np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2)))
            if len(returns)
            else 0.0
        )
        if downside_deviation > 0:
            sortino = float(
                returns.mean() / downside_deviation * np.sqrt(annualization_periods)
            )
        if equity[-1] > 0:
            annual_return = float(
                equity[-1] ** (annualization_periods / len(equity)) - 1.0
            )
            max_dd = abs(float(np.min(drawdown)))
            if max_dd > 0:
                calmar = annual_return / max_dd
    return {
        "net_cumulative_return": float(equity[-1] - 1.0),
        "annualized_return": annual_return,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "maximum_drawdown": float(np.min(drawdown)),
        "calmar_ratio": calmar,
        "profit_factor": float(gains / losses) if losses > 0 else None,
        "win_rate": float(wins.mean()) if len(wins) else None,
        "average_trade_return": float(pnl.mean()) if len(pnl) else None,
        "average_winning_trade": float(pnl[pnl > 0].mean())
        if np.any(pnl > 0)
        else None,
        "average_losing_trade": float(pnl[pnl < 0].mean()) if np.any(pnl < 0) else None,
        "top_5_winning_trades_share_of_gains": top_trade_share,
        "expectancy_per_trade": float(pnl.mean()) if len(pnl) else None,
        "average_holding_observations": float(trades["holding_observations"].mean())
        if len(trades)
        else None,
        "trade_count": int(len(trades)),
        "turnover_per_observation": (
            float(2.0 * trades["exposure"].sum() / len(equity)) if len(trades) else 0.0
        ),
        "exposure_fraction": float(
            (equity_curve.loc[equity_series.index, "position"] != 0).mean()
        ),
        "annualization_assumption": annualization_label,
        "total_transaction_cost_bps": float(trades["cost_bps_per_side"].sum() * 2)
        if len(trades)
        else 0.0,
        "total_financing_cost_bps": (
            float(
                (
                    trades["holding_observations"]
                    * trades["financing_bps_per_observation"]
                ).sum()
            )
            if len(trades)
            else 0.0
        ),
        "total_cost_bps": (
            float(
                trades["cost_bps_per_side"].sum() * 2
                + (
                    trades["holding_observations"]
                    * trades["financing_bps_per_observation"]
                ).sum()
            )
            if len(trades)
            else 0.0
        ),
    }
