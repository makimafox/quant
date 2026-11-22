"""Additional source-native descriptive features for the feature matrix batch.

All transforms preserve source row order and missing values. Their observation
dates do not establish historical point-in-time availability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


AVAILABILITY_STATUS = "HISTORICAL_DESCRIPTIVE_ONLY"


def build_market_supplemental_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add close momentum, trailing drawdown, and prior-range opening gap."""
    close = pd.to_numeric(frame["close"], errors="coerce").astype(float)
    if "price_status" in frame:
        close = close.where(frame["price_status"].astype(str).eq("observed"))
    result = pd.DataFrame(index=frame.index)
    for horizon in (5, 60):
        result[f"momentum_{horizon}"] = close.div(close.shift(horizon)).sub(1.0)
    trailing_peak = close.rolling(20, min_periods=20).max()
    result["drawdown_20"] = close.div(trailing_peak).sub(1.0)

    open_ = pd.to_numeric(frame["open"], errors="coerce").astype(float)
    high = pd.to_numeric(frame["high"], errors="coerce").astype(float)
    low = pd.to_numeric(frame["low"], errors="coerce").astype(float)
    valid = close.notna() & open_.gt(0) & high.gt(0) & low.gt(0)
    if "ohlc_valid" in frame:
        flags = frame["ohlc_valid"].map(
            {True: True, False: False, "true": True, "false": False}
        )
        valid &= flags.fillna(False).astype(bool)
    previous_high = high.shift(1)
    previous_low = low.shift(1)
    previous_close = close.shift(1)
    valid_pair = valid & valid.shift(1, fill_value=False)
    gap = pd.Series(np.nan, index=frame.index, dtype=float)
    gap.loc[valid_pair] = 0.0
    gap_up = valid_pair & open_.gt(previous_high)
    gap_down = valid_pair & open_.lt(previous_low)
    gap.loc[gap_up] = (
        open_.loc[gap_up] - previous_high.loc[gap_up]
    ) / previous_close.loc[gap_up]
    gap.loc[gap_down] = (
        open_.loc[gap_down] - previous_low.loc[gap_down]
    ) / previous_close.loc[gap_down]
    result["opening_gap_to_prior_range_pct"] = gap
    return result.replace([np.inf, -np.inf], np.nan)


def build_macro_supplemental_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add a full-window standardized macro level per native series."""
    values = pd.to_numeric(frame["value"], errors="coerce").astype(float)
    mean = values.rolling(20, min_periods=20).mean()
    std = values.rolling(20, min_periods=20).std(ddof=0).where(lambda x: x > 0)
    return pd.DataFrame(
        {"macro_level_zscore_20": values.sub(mean).div(std)}, index=frame.index
    )


def build_cot_supplemental_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add a 13-report change and net-to-gross positioning ratio."""
    net = pd.to_numeric(frame["net_speculative_position"], errors="coerce").astype(
        float
    )
    long = pd.to_numeric(frame["noncomm_long"], errors="coerce").astype(float)
    short = pd.to_numeric(frame["noncomm_short"], errors="coerce").astype(float)
    spread = pd.to_numeric(frame["noncomm_spread"], errors="coerce").astype(float)
    gross = long + short + spread
    change = net.sub(net.shift(13))
    net_to_gross = net.div(gross.where(gross > 0))
    return pd.DataFrame(
        {
            "cot_net_position_change_13_reports": change,
            "cot_net_to_gross_position_share": net_to_gross,
        },
        index=frame.index,
    ).replace([np.inf, -np.inf], np.nan)
