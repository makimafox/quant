"""Reusable descriptive price-structure features for native market series.

Historical availability of the warehouse bars is not authenticated. These
features are therefore marked HISTORICAL_DESCRIPTIVE_ONLY and are not approved
for point-in-time backtests or predictive model inputs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


DEFAULT_LOOKBACK = 20
FEATURE_VERSION = "1.0.0"
AVAILABILITY_CLASS = "HISTORICAL_DESCRIPTIVE_ONLY"


def price_structure_feature_definitions(
    lookback: int = DEFAULT_LOOKBACK,
) -> list[dict[str, Any]]:
    """Return stable, serializable definitions for the supported transforms."""
    _validate_lookback(lookback)
    return [
        {
            "feature_id": f"price_path_efficiency_{lookback}",
            "dataset_id": "public.market_prices",
            "source_columns": ["symbol", "trade_date", "close", "price_status"],
            "formula": (
                f"abs(log(close_t / close_(t-{lookback}))) / "
                f"sum(abs(log(close_i / close_(i-1))) over the {lookback} latest returns)"
            ),
            "lookback": lookback,
            "required_history": lookback + 1,
            "availability_rule": "Uses current and prior native rows as stored; historical bar availability is unverified.",
            "missing_value_policy": "Preserve NaN until a complete finite positive-close window; zero path length is NaN.",
            "hypothesis_id": "DESCRIPTIVE-PRICE-PATH-EFFICIENCY",
            "version": FEATURE_VERSION,
            "dependency_offsets": list(range(-lookback, 1)),
            "availability_class": AVAILABILITY_CLASS,
            "predictive_eligible": False,
        },
        {
            "feature_id": f"price_directional_balance_{lookback}",
            "dataset_id": "public.market_prices",
            "source_columns": ["symbol", "trade_date", "close", "price_status"],
            "formula": (
                f"mean(sign(log(close_i / close_(i-1))) over the {lookback} latest returns)"
            ),
            "lookback": lookback,
            "required_history": lookback + 1,
            "availability_rule": "Uses current and prior native rows as stored; historical bar availability is unverified.",
            "missing_value_policy": "Preserve NaN until a complete finite positive-close window; zero return contributes sign 0.",
            "hypothesis_id": "DESCRIPTIVE-DIRECTIONAL-IMBALANCE",
            "version": FEATURE_VERSION,
            "dependency_offsets": list(range(-lookback, 1)),
            "availability_class": AVAILABILITY_CLASS,
            "predictive_eligible": False,
        },
    ]


def _validate_lookback(lookback: int) -> None:
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 1:
        raise ValueError("lookback must be a positive integer")


def _dates_for(bars: pd.DataFrame) -> pd.Series:
    if "trade_date" in bars.columns:
        dates = pd.to_datetime(bars["trade_date"], errors="coerce")
    elif isinstance(bars.index, pd.DatetimeIndex):
        dates = pd.Series(bars.index, index=bars.index)
    else:
        raise ValueError("bars must contain trade_date or have a DatetimeIndex")
    if dates.isna().any():
        raise ValueError("trade_date values must be valid")
    return dates.reset_index(drop=True)


def build_price_structure_features(
    bars: pd.DataFrame,
    lookback: int = DEFAULT_LOOKBACK,
) -> pd.DataFrame:
    """Build causal trailing price-structure features for one or many symbols.

    `bars` must contain `close` and either a `trade_date` column or a
    DatetimeIndex. If `symbol` exists, every instrument is transformed
    independently. The input must be chronological within each symbol, with no
    duplicate symbol/date keys. Missing/nonpositive closes invalidate returns
    touching them and any rolling window containing those returns.

    Results preserve input row order and index. Values describe stored history
    only: this function does not claim that a dated bar was available at that
    historical date.
    """
    _validate_lookback(lookback)
    if "close" not in bars.columns:
        raise ValueError("bars must contain close")
    if not bars.index.is_unique:
        raise ValueError("input index must be unique to preserve row identity")

    work = bars.copy()
    work["__row_position"] = np.arange(len(work))
    dates = _dates_for(bars)
    work["__trade_date"] = dates.to_numpy()
    symbol_column = "symbol" if "symbol" in work.columns else None
    if symbol_column is None:
        work["__symbol_group"] = "__single_instrument__"
        symbol_column = "__symbol_group"
    if work[symbol_column].isna().any():
        raise ValueError("symbol values must be present when the symbol column exists")

    close = pd.to_numeric(work["close"], errors="coerce").astype(float)
    if (close.dropna() <= 0).any():
        raise ValueError("close must be positive where present")
    if "price_status" in work:
        status = work["price_status"].astype("string")
        allowed = {"observed", "invalid_close"}
        if (~status.isin(allowed)).any():
            raise ValueError("price_status contains unsupported values")
        close = close.where(status.eq("observed"))
    work["__close_numeric"] = close
    outputs = np.full((len(work), 2), np.nan, dtype=float)

    for _, group in work.groupby(symbol_column, sort=False, dropna=False):
        group = group.sort_values("__row_position", kind="stable")
        group_dates = group["__trade_date"]
        if group_dates.duplicated().any():
            raise ValueError("trade_date must be unique within each symbol")
        if not group_dates.is_monotonic_increasing:
            raise ValueError("bars must be chronological within each symbol")

        values = group["__close_numeric"].reset_index(drop=True)
        returns = np.log(values).diff()
        absolute_path = returns.abs().rolling(lookback, min_periods=lookback).sum()
        net_move = (np.log(values) - np.log(values.shift(lookback))).abs()
        efficiency = net_move.div(absolute_path.where(absolute_path > 0))
        signs = np.sign(returns)
        direction = signs.rolling(lookback, min_periods=lookback).mean()

        positions = group["__row_position"].to_numpy(dtype=int)
        outputs[positions, 0] = efficiency.to_numpy(dtype=float)
        outputs[positions, 1] = direction.to_numpy(dtype=float)

    result = pd.DataFrame(
        outputs,
        index=bars.index,
        columns=[
            f"price_path_efficiency_{lookback}",
            f"price_directional_balance_{lookback}",
        ],
    )
    return result.replace([np.inf, -np.inf], np.nan)
