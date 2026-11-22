"""Descriptive dynamics of observed daily trading ranges.

This module adds range persistence, which differs from rolling range-volatility
estimators: it measures serial dependence in log(high / low), not the average
or sum of squared range observations. Warehouse dates do not establish when a
bar was complete or first available, so outputs remain descriptive only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


AVAILABILITY_CLASS = "HISTORICAL_DESCRIPTIVE_ONLY"
DEFAULT_WINDOW = 20


def feature_definitions(window: int = DEFAULT_WINDOW) -> list[dict[str, Any]]:
    """Return the contract for lag-one autocorrelation of log daily range."""
    _validate_window(window)
    return [
        {
            "feature_id": f"log_range_autocorrelation_1_{window}",
            "dataset_id": "public.market_prices",
            "source_columns": [
                "symbol",
                "trade_date",
                "high",
                "low",
                "price_status",
                "ohlc_valid",
            ],
            "formula": (
                f"corr(log(high/low)_(t-{window}:t-1), "
                f"log(high/low)_(t-{window - 1}:t)) over {window} adjacent pairs"
            ),
            "lookback": window,
            "required_history": window + 1,
            "availability_rule": "Uses the current and prior native OHLC rows; historical bar completion and first availability are unverified.",
            "missing_value_policy": "Require a complete valid range window; constant or insufficient-variation pairs yield NaN.",
            "hypothesis_id": "DESCRIPTIVE-RANGE-PERSISTENCE",
            "version": "1.0.0",
            "availability_status": AVAILABILITY_CLASS,
            "dependency_offsets": list(range(-window, 1)),
            "predictive_eligible": False,
            "prior_work": "Range-volatility estimators summarize range magnitude; this feature measures serial dependence of log range. Existing close-return clustering candidates were reviewed and rejected as duplicates.",
        }
    ]


def build_volatility_dynamics_features(
    bars: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
) -> pd.DataFrame:
    """Compute rolling lag-one autocorrelation of log high/low range.

    ``window`` is the number of adjacent pairs, requiring ``window + 1`` valid
    daily range observations. Results preserve row order and index, and each
    symbol is computed independently. Incomplete and constant windows remain
    NaN. A range involving the current row makes the output descriptive only.
    """
    _validate_window(window)
    required = {"trade_date", "high", "low"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"bars missing required columns: {sorted(missing)}")
    if not bars.index.is_unique:
        raise ValueError("input index must be unique to preserve row identity")

    dates = pd.to_datetime(bars["trade_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("trade_date must contain valid timestamps")
    if "symbol" in bars and bars["symbol"].isna().any():
        raise ValueError("symbol must be present for every row")

    high = pd.to_numeric(bars["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(bars["low"], errors="coerce").to_numpy(dtype=float)
    valid = (
        np.isfinite(high) & np.isfinite(low) & (high > 0) & (low > 0) & (high >= low)
    )
    if "price_status" in bars:
        status = bars["price_status"].astype("string")
        if (~status.isin(("observed", "invalid_close", "missing"))).any():
            raise ValueError("price_status contains an unsupported value")
        valid &= status.eq("observed").to_numpy()
    if "ohlc_valid" in bars:
        flag = bars["ohlc_valid"].map(
            {True: True, False: False, "true": True, "false": False}
        )
        if flag.isna().any():
            raise ValueError("ohlc_valid must contain boolean values")
        valid &= flag.to_numpy(dtype=bool)

    log_range = np.full(len(bars), np.nan, dtype=float)
    log_range[valid] = np.log(high[valid] / low[valid])
    output = np.full(len(bars), np.nan, dtype=float)
    symbol_column = "symbol" if "symbol" in bars else None
    if symbol_column:
        groups = bars.groupby(symbol_column, sort=False, dropna=False).indices.values()
    else:
        groups = (np.arange(len(bars), dtype=int),)

    for positions in groups:
        positions = np.asarray(positions, dtype=int)
        group_dates = dates.iloc[positions]
        if group_dates.duplicated().any() or not group_dates.is_monotonic_increasing:
            raise ValueError(
                "trade_date must be strictly increasing and unique within each symbol"
            )
        values = pd.Series(log_range[positions], dtype=float)

        def lag_one_corr(sample: np.ndarray) -> float:
            left = sample[:-1]
            right = sample[1:]
            if not (np.isfinite(left).all() and np.isfinite(right).all()):
                return np.nan
            if np.ptp(left) == 0 or np.ptp(right) == 0:
                return np.nan
            return float(np.corrcoef(left, right)[0, 1])

        rolling = values.rolling(window + 1, min_periods=window + 1).apply(
            lag_one_corr, raw=True
        )
        output[positions] = rolling.to_numpy(dtype=float)

    return pd.DataFrame(
        {f"log_range_autocorrelation_1_{window}": output},
        index=bars.index,
    )


def _validate_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError("window must be an integer of at least 2 adjacent pairs")
