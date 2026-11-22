"""Reusable descriptive volatility transforms for native OHLC price series.

This module reuses previously researched volatility families. Results are
historical descriptive transforms: the warehouse's daily observation labels do
not authenticate bar-completion or first-availability times.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


RESEARCH_STATUS = "HISTORICAL_DESCRIPTIVE_ONLY"
FEATURE_FAMILIES = (
    "realized_volatility",
    "parkinson_volatility",
    "garman_klass_volatility",
)


def feature_definitions(window: int = 20) -> list[dict[str, Any]]:
    """Return contracts for the three established estimators at ``window``."""
    _validate_window(window)
    return [
        {
            "feature_id": f"realized_volatility_{window}",
            "dataset_id": "public.market_prices",
            "source_columns": ["symbol", "trade_date", "close", "price_status"],
            "formula": f"sqrt(sum(log(close_i / close_(i-1))^2, i=t-{window - 1}..t))",
            "lookback": window,
            "required_history": window + 1,
            "availability_rule": "Requires the current and previous close rows; actual historical bar availability is unverified.",
            "missing_value_policy": "Full window required; missing/non-observed close in any dependency leaves output NaN.",
            "hypothesis_id": "REUSE-REALIZED-VOLATILITY-FAMILY",
            "semantic_version": "1.0.0",
            "research_status": RESEARCH_STATUS,
            "prior_work": "Existing family: close-based realized volatility has been repeatedly studied; this is reusable multi-instrument engineering, not a new finding.",
        },
        {
            "feature_id": f"parkinson_volatility_{window}",
            "dataset_id": "public.market_prices",
            "source_columns": [
                "symbol",
                "trade_date",
                "high",
                "low",
                "price_status",
                "ohlc_valid",
            ],
            "formula": f"sqrt(mean(log(high_i / low_i)^2, i=t-{window - 1}..t) / (4*log(2)))",
            "lookback": window,
            "required_history": window,
            "availability_rule": "Requires each current-window OHLC bar to be complete; historical completion/availability is unverified.",
            "missing_value_policy": "Full window required; missing or ohlc_valid=false high/low in any dependency leaves output NaN.",
            "hypothesis_id": "REUSE-RANGE-VOLATILITY-FAMILY",
            "semantic_version": "1.0.0",
            "research_status": RESEARCH_STATUS,
            "prior_work": "Existing family: Parkinson range volatility was previously implemented and screened; this is reusable multi-instrument engineering, not a new finding.",
            "assumptions": [
                "Continuous zero-drift diffusion approximation; jumps and session boundaries affect interpretation."
            ],
        },
        {
            "feature_id": f"garman_klass_volatility_{window}",
            "dataset_id": "public.market_prices",
            "source_columns": [
                "symbol",
                "trade_date",
                "open",
                "high",
                "low",
                "close",
                "price_status",
                "ohlc_valid",
            ],
            "formula": f"sqrt(mean(0.5*log(high_i/low_i)^2 - (2*log(2)-1)*log(close_i/open_i)^2, i=t-{window - 1}..t))",
            "lookback": window,
            "required_history": window,
            "availability_rule": "Requires each current-window OHLC bar to be complete; historical completion/availability is unverified.",
            "missing_value_policy": "Full window required; missing or ohlc_valid=false OHLC in any dependency leaves output NaN; zero variance maps to zero.",
            "hypothesis_id": "REUSE-RANGE-VOLATILITY-FAMILY",
            "semantic_version": "1.0.0",
            "research_status": RESEARCH_STATUS,
            "prior_work": "Existing family: Garman-Klass OHLC variance was previously evaluated; this is reusable multi-instrument engineering, not a new finding.",
            "assumptions": [
                "Estimator's diffusion/session assumptions may fail with jumps or market closures."
            ],
        },
    ]


def build_volatility_features(bars: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Build trailing volatility columns independently for one or many symbols.

    Input must have ``trade_date``, ``close``, ``open``, ``high``, and ``low``.
    If present, ``symbol`` partitions independent series. Dates must be strictly
    increasing and unique within each series; input row and index order are
    preserved. Warmup and incomplete windows remain NaN. The transform uses
    current-row OHLC values and makes no historical availability claim.
    """
    _validate_window(window)
    required = {"trade_date", "open", "high", "low", "close"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"bars missing required columns: {sorted(missing)}")

    dates = pd.to_datetime(bars["trade_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("trade_date must contain valid timestamps")
    numeric: dict[str, np.ndarray] = {}
    for name in ("open", "high", "low", "close"):
        values = pd.to_numeric(bars[name], errors="coerce").to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError(f"{name} must not contain infinite values")
        if ((values <= 0) & np.isfinite(values)).any():
            raise ValueError(f"{name} must be positive where observed")
        numeric[name] = values

    observed_close = np.ones(len(bars), dtype=bool)
    if "price_status" in bars.columns:
        status = bars["price_status"].astype("string")
        recognized = status.isin(("observed", "invalid_close", "missing"))
        if (~recognized).any():
            raise ValueError("price_status contains an unsupported value")
        observed_close = status.eq("observed").to_numpy()
        numeric["close"] = np.where(observed_close, numeric["close"], np.nan)

    if "ohlc_valid" in bars.columns:
        flags = bars["ohlc_valid"].map(
            {True: True, False: False, "true": True, "false": False}
        )
        if flags.isna().any():
            raise ValueError("ohlc_valid must contain boolean values")
        valid_ohlc = flags.to_numpy(dtype=bool) & observed_close
        for name in ("open", "high", "low"):
            numeric[name] = np.where(valid_ohlc, numeric[name], np.nan)

    observed_ohlc = np.column_stack(
        [np.isfinite(numeric[name]) for name in ("open", "high", "low", "close")]
    ).all(axis=1)
    coherent = (
        (numeric["high"] >= numeric["low"])
        & (numeric["low"] <= numeric["open"])
        & (numeric["open"] <= numeric["high"])
        & (numeric["low"] <= numeric["close"])
        & (numeric["close"] <= numeric["high"])
    )
    if (observed_ohlc & ~coherent).any():
        raise ValueError(
            "observed OHLC rows must have a coherent high-low range containing open and close"
        )

    if "symbol" in bars.columns:
        if bars["symbol"].isna().any():
            raise ValueError("symbol must be present for every row")
        groups = bars.groupby("symbol", sort=False, dropna=False).indices.values()
    else:
        groups = (np.arange(len(bars), dtype=int),)

    output = {
        f"realized_volatility_{window}": np.full(len(bars), np.nan, dtype=float),
        f"parkinson_volatility_{window}": np.full(len(bars), np.nan, dtype=float),
        f"garman_klass_volatility_{window}": np.full(len(bars), np.nan, dtype=float),
    }

    for positions in groups:
        positions = np.asarray(positions, dtype=int)
        group_dates = dates.iloc[positions]
        if group_dates.duplicated().any() or not group_dates.is_monotonic_increasing:
            raise ValueError(
                "trade_date must be strictly increasing and unique within each symbol"
            )

        close = pd.Series(numeric["close"][positions], dtype=float)
        log_return = np.log(close).diff()
        realized_variance = log_return.pow(2).rolling(window, min_periods=window).sum()
        output[f"realized_volatility_{window}"][positions] = np.sqrt(
            realized_variance.to_numpy()
        )

        high = pd.Series(numeric["high"][positions], dtype=float)
        low = pd.Series(numeric["low"][positions], dtype=float)
        open_ = pd.Series(numeric["open"][positions], dtype=float)
        log_range = np.log(high.div(low))
        parkinson_variance = (
            log_range.pow(2)
            .rolling(window, min_periods=window)
            .mean()
            .div(4 * math.log(2))
        )
        output[f"parkinson_volatility_{window}"][positions] = np.sqrt(
            parkinson_variance.to_numpy()
        )

        log_co = np.log(close.div(open_))
        gk_increment = 0.5 * log_range.pow(2) - (2 * math.log(2) - 1) * log_co.pow(2)
        gk_variance = gk_increment.rolling(window, min_periods=window).mean()
        output[f"garman_klass_volatility_{window}"][positions] = np.sqrt(
            gk_variance.where(gk_variance >= 0).to_numpy()
        )

    result = pd.DataFrame(output, index=bars.index)
    result.attrs["research_status"] = RESEARCH_STATUS
    result.attrs["feature_definitions"] = feature_definitions(window)
    result.attrs["timing_scope"] = (
        "Historical descriptive transforms only. trade_date labels are not bar-completion or first-availability evidence."
    )
    return result


def _validate_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer")
