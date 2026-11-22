"""Descriptive candle-body and inter-observation opening transforms.

These describe stored rows only; trade_date is not a verified bar-end or
first-availability clock. The open/previous-close feature carries no session
or overnight interpretation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


AVAILABILITY_CLASS = "HISTORICAL_DESCRIPTIVE_ONLY"
FEATURE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "feature_id": "candle_body_range_fraction",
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
        "formula": "(close_t - open_t) / (high_t - low_t)",
        "lookback": 0,
        "required_history": 1,
        "availability_rule": "Uses one stored OHLC row; bar completion and first availability are unverified.",
        "missing_value_policy": "NaN for non-observed/invalid OHLC or zero range; preserve source row.",
        "hypothesis_id": "DESCRIPTIVE-CANDLE-BODY-FRACTION",
        "version": "1.0.0",
        "availability_class": AVAILABILITY_CLASS,
        "predictive_eligible": False,
        "units": "signed fraction of high-low range; valid values lie in [-1, 1]",
    },
    {
        "feature_id": "open_to_prior_close_log_change",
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
        "formula": "log(open_t / close_(t-1)), where t-1 is the previous stored native row for the same symbol",
        "lookback": 1,
        "required_history": 2,
        "availability_rule": "Uses current stored open and previous stored close; session meaning and historical availability are unverified.",
        "missing_value_policy": "NaN on first row or when either dependency is non-observed/invalid; preserve source row.",
        "hypothesis_id": "DESCRIPTIVE-OPEN-TO-PRIOR-CLOSE-CHANGE",
        "version": "1.0.0",
        "availability_class": AVAILABILITY_CLASS,
        "predictive_eligible": False,
        "units": "log price ratio; no overnight/session interpretation",
    },
]


def feature_definitions() -> list[dict[str, Any]]:
    """Return serializable formulas and timing contracts for candle features."""
    return [dict(definition) for definition in FEATURE_DEFINITIONS]


def build_market_dynamics_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute OHLC body fraction and opening change, preserving row identity.

    ``bars`` must be chronological and unique within each symbol. A row is
    usable only when its source status is observed and (when supplied) its
    ``ohlc_valid`` flag is true. Invalid source rows produce NaN, while an
    internally inconsistent row marked valid fails closed.
    """
    required = {"trade_date", "open", "high", "low", "close"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"bars missing required columns: {sorted(missing)}")
    if not bars.index.is_unique:
        raise ValueError("input index must be unique to preserve row identity")

    dates = pd.to_datetime(bars["trade_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("trade_date must contain valid timestamps")
    symbol_column = "symbol" if "symbol" in bars.columns else None
    if symbol_column and bars[symbol_column].isna().any():
        raise ValueError("symbol must be present for every row")
    groups = (
        bars.groupby(symbol_column, sort=False, dropna=False).indices.values()
        if symbol_column
        else (np.arange(len(bars), dtype=int),)
    )
    for positions in groups:
        group_dates = dates.iloc[np.asarray(positions, dtype=int)]
        if group_dates.duplicated().any() or not group_dates.is_monotonic_increasing:
            raise ValueError(
                "trade_date must be strictly increasing and unique within each symbol"
            )

    numeric: dict[str, np.ndarray] = {}
    for column in ("open", "high", "low", "close"):
        values = pd.to_numeric(bars[column], errors="coerce").to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError(f"{column} must not contain infinite values")
        numeric[column] = values

    observed = np.ones(len(bars), dtype=bool)
    if "price_status" in bars:
        status = bars["price_status"].astype("string")
        supported = status.isin(("observed", "invalid_close", "missing"))
        if (~supported).any():
            raise ValueError("price_status contains an unsupported value")
        observed &= status.eq("observed").to_numpy()
    if "ohlc_valid" in bars:
        flags = bars["ohlc_valid"].map(
            {True: True, False: False, "true": True, "false": False}
        )
        if flags.isna().any():
            raise ValueError("ohlc_valid must contain boolean values")
        observed &= flags.to_numpy(dtype=bool)

    finite = np.column_stack(
        [np.isfinite(numeric[name]) for name in ("open", "high", "low", "close")]
    ).all(axis=1)
    positive = np.ones(len(bars), dtype=bool)
    for values in numeric.values():
        positive &= values > 0
    coherent = (
        (numeric["high"] >= numeric["low"])
        & (numeric["low"] <= numeric["open"])
        & (numeric["open"] <= numeric["high"])
        & (numeric["low"] <= numeric["close"])
        & (numeric["close"] <= numeric["high"])
    )
    if (observed & finite & (~positive | ~coherent)).any():
        raise ValueError("observed OHLC rows must be positive and coherent")
    usable = observed & finite & positive & coherent

    candle_range = numeric["high"] - numeric["low"]
    valid_range = usable & (candle_range > 0)
    body_fraction = np.full(len(bars), np.nan, dtype=float)
    open_to_prior_close = np.full(len(bars), np.nan, dtype=float)
    body_fraction[valid_range] = (
        numeric["close"][valid_range] - numeric["open"][valid_range]
    ) / candle_range[valid_range]
    for positions in groups:
        positions = np.asarray(positions, dtype=int)
        if len(positions) < 2:
            continue
        current = positions[1:]
        previous = positions[:-1]
        valid_pair = usable[current] & usable[previous]
        output_positions = current[valid_pair]
        source_positions = previous[valid_pair]
        open_to_prior_close[output_positions] = np.log(
            numeric["open"][output_positions] / numeric["close"][source_positions]
        )

    result = pd.DataFrame(
        {
            "candle_body_range_fraction": body_fraction,
            "open_to_prior_close_log_change": open_to_prior_close,
        },
        index=bars.index,
    )
    result.attrs["availability_class"] = AVAILABILITY_CLASS
    result.attrs["feature_definitions"] = feature_definitions()
    result.attrs["timing_scope"] = (
        "Historical descriptive only; trade_date does not prove bar completion or first availability."
    )
    return result
