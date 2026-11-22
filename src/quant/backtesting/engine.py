"""Close-to-close event simulation with explicit next-observation execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    horizon: int
    cost_bps_per_side: float = 5.0
    financing_bps_per_observation: float = 0.0
    position_size: float = 1.0
    max_leverage: float = 1.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.horizon, bool)
            or not isinstance(self.horizon, int)
            or self.horizon < 1
        ):
            raise ValueError("horizon must be a positive integer")
        if (
            not np.isfinite(self.cost_bps_per_side)
            or self.cost_bps_per_side < 0
            or not np.isfinite(self.financing_bps_per_observation)
            or self.financing_bps_per_observation < 0
            or not np.isfinite(self.position_size)
            or self.position_size < 0
            or not np.isfinite(self.max_leverage)
            or self.max_leverage < 0
        ):
            raise ValueError(
                "costs, size, and leverage must be finite and non-negative"
            )


def simulate_strategy(
    signals: np.ndarray,
    close: np.ndarray,
    dates: pd.Series | pd.Index,
    config: BacktestConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute at the next observed Gold close and hold H observations.

    Each signal is known after the preceding feature observation. It is entered
    at the current row close, the next available executable price. Later
    signals are ignored while a position is open. Costs apply on both sides.
    """
    signal = np.asarray(signals, dtype=float)
    prices = np.asarray(close, dtype=float)
    stamps = pd.Index(dates)
    if (
        signal.ndim != 1
        or prices.ndim != 1
        or len(signal) != len(prices)
        or len(stamps) != len(prices)
        or len(prices) < 2
        or not np.isfinite(signal).all()
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):
        raise ValueError(
            "signals, positive closes, and dates must be aligned finite vectors"
        )
    exposure_limit = min(config.position_size, config.max_leverage)
    signal = np.clip(signal, -exposure_limit, exposure_limit)
    fee_rate = config.cost_bps_per_side / 10_000.0
    financing_rate = config.financing_bps_per_observation / 10_000.0
    equity = 1.0
    active: dict | None = None
    curve: list[dict] = []
    trades: list[dict] = []

    for i in range(len(prices)):
        if active is not None and i > active["entry_index"]:
            interval_return = prices[i] / prices[i - 1] - 1.0
            equity *= max(
                0.0, 1.0 + active["direction"] * active["exposure"] * interval_return
            )
            active["held_observations"] += 1
            equity *= max(0.0, 1.0 - active["exposure"] * financing_rate)
            if i >= active["exit_index"] or equity == 0.0:
                equity *= max(0.0, 1.0 - active["exposure"] * fee_rate)
                entry_equity = active["equity_before_entry"]
                trades.append(
                    {
                        "entry_date": str(stamps[active["entry_index"]]),
                        "exit_date": str(stamps[i]),
                        "entry_price": float(prices[active["entry_index"]]),
                        "exit_price": float(prices[i]),
                        "direction": int(active["direction"]),
                        "exposure": float(active["exposure"]),
                        "holding_observations": int(active["held_observations"]),
                        "net_return_on_entry_equity": float(
                            equity / entry_equity - 1.0
                        ),
                        "cost_bps_per_side": config.cost_bps_per_side,
                        "financing_bps_per_observation": config.financing_bps_per_observation,
                    }
                )
                active = None

        if (
            active is None
            and i < len(prices) - config.horizon
            and signal[i] != 0
            and equity > 0
        ):
            exposure = abs(signal[i])
            equity_before_entry = equity
            equity *= max(0.0, 1.0 - exposure * fee_rate)
            active = {
                "entry_index": i,
                "exit_index": i + config.horizon,
                "direction": float(np.sign(signal[i])),
                "exposure": exposure,
                "held_observations": 0,
                "equity_before_entry": equity_before_entry,
            }
        position = 0.0 if active is None else active["direction"] * active["exposure"]
        curve.append(
            {
                "date": str(stamps[i]),
                "equity": equity,
                "position": position,
                "cash_balance": equity * (1.0 - abs(position)),
                "position_notional": equity * position,
            }
        )

    equity_frame = pd.DataFrame(curve)
    if active is not None:
        # A trade without its planned exit is censored and not reported as closed.
        censored = equity_frame.index >= active["entry_index"]
        equity_frame.loc[
            censored, ["equity", "position", "cash_balance", "position_notional"]
        ] = np.nan
    return equity_frame, pd.DataFrame(trades)


def benchmark_forecasts(train_returns: np.ndarray, count: int) -> dict[str, np.ndarray]:
    """Past-only zero-return, price-persistence, and historical-mean forecasts."""
    values = np.asarray(train_returns, dtype=float)
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or count < 1
    ):
        raise ValueError(
            "benchmark inputs must be non-empty finite returns and positive count"
        )
    mean = float(values.mean())
    zero = np.zeros(count, dtype=float)
    return {
        "zero_return": zero,
        "persistence_price": zero.copy(),
        "historical_mean_return": np.full(count, mean, dtype=float),
    }


def technical_benchmark_signals(close: np.ndarray, *, momentum: bool) -> np.ndarray:
    """Simple past-only 20-observation momentum or mean-reversion signal."""
    prices = np.asarray(close, dtype=float)
    if (
        prices.ndim != 1
        or len(prices) < 2
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):
        raise ValueError("technical benchmark requires aligned positive closes")
    returns = np.r_[0.0, np.diff(np.log(prices))]
    rolling = (
        pd.Series(returns)
        .rolling(20, min_periods=10)
        .sum()
        .shift(1)
        .fillna(0)
        .to_numpy()
    )
    sign = np.sign(rolling)
    return sign if momentum else -sign


def trade_log_return_attribution(
    trades: pd.DataFrame,
    close: np.ndarray,
    dates: pd.Series | pd.Index,
) -> dict[str, float | int]:
    """Decompose trades into additive portfolio log-return contributions.

    Long and short market P&L, round-trip fees, and financing are summed in log
    space, which is additive under the backtest's multiplicative equity model.
    Summing per-trade simple returns is not a valid portfolio attribution.
    """
    prices = np.asarray(close, dtype=float)
    stamps = pd.Index(pd.to_datetime(pd.Index(dates), errors="raise")).strftime(
        "%Y-%m-%d"
    )
    if (
        prices.ndim != 1
        or len(prices) != len(stamps)
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
        or stamps.has_duplicates
        or not stamps.is_monotonic_increasing
    ):
        raise ValueError(
            "attribution needs aligned positive closes and unique chronological dates"
        )
    date_to_index = {stamp: i for i, stamp in enumerate(stamps)}
    long_log = short_log = transaction_log = financing_log = 0.0
    long_trades = short_trades = 0
    for trade in trades.itertuples(index=False):
        entry = pd.to_datetime(trade.entry_date, errors="raise").strftime("%Y-%m-%d")
        exit_ = pd.to_datetime(trade.exit_date, errors="raise").strftime("%Y-%m-%d")
        if entry not in date_to_index or exit_ not in date_to_index:
            raise ValueError(
                "trade entry and exit dates must exist in attribution prices"
            )
        first, last = date_to_index[entry], date_to_index[exit_]
        if last <= first:
            raise ValueError("trade exit must follow entry")
        direction, exposure = int(trade.direction), float(trade.exposure)
        if direction not in (-1, 1) or not np.isfinite(exposure) or exposure < 0:
            raise ValueError("trade direction and exposure are invalid")
        interval_returns = prices[first + 1 : last + 1] / prices[first:last] - 1.0
        gross_factor = 1.0 + direction * exposure * interval_returns
        if (gross_factor <= 0).any():
            raise ValueError(
                "trade exposure and close returns produce non-positive equity"
            )
        gross_log = float(np.log(gross_factor).sum())
        if direction == 1:
            long_log += gross_log
            long_trades += 1
        else:
            short_log += gross_log
            short_trades += 1
        fee_factor = 1.0 - exposure * float(trade.cost_bps_per_side) / 10_000.0
        finance_factor = (
            1.0 - exposure * float(trade.financing_bps_per_observation) / 10_000.0
        )
        if fee_factor <= 0 or finance_factor <= 0:
            raise ValueError("cost assumptions produce non-positive equity multipliers")
        transaction_log += 2.0 * np.log(fee_factor)
        financing_log += int(trade.holding_observations) * np.log(finance_factor)
    return {
        "long_trades": long_trades,
        "short_trades": short_trades,
        "long_gross_log_contribution": long_log,
        "short_gross_log_contribution": short_log,
        "transaction_cost_log_contribution": transaction_log,
        "financing_log_contribution": financing_log,
        "reconstructed_total_log_return": long_log
        + short_log
        + transaction_log
        + financing_log,
    }
