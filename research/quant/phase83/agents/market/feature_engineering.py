"""Causal, per-instrument market candidate transforms for Phase 83.

Output is descriptive candidate research until source-level bar completion and
operation-specific model/target eligibility are verified. This module does not
load the warehouse and never constructs a target.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

WINDOW = 20
TOP_K = 2
FEATURES = (
    "log_downside_upside_semivariance_ratio_20",
    "sign_transition_persistence_20",
    "top2_absolute_return_share_20",
)


def feature_definitions() -> list[dict[str, Any]]:
    return [
        {
            "feature_id": FEATURES[0],
            "hypothesis_id": "P83-MKT-H1",
            "formula": "log(sum(min(r_i,0)^2) / sum(max(r_i,0)^2)), i=t-19..t",
            "lookback_returns": 20,
            "required_closes": 21,
            "distinct_from": ["downside_semivolatility_20", "realized_volatility_20"],
            "missing_policy": "NaN unless all 20 returns are finite and both downside and upside semivariances are positive.",
            "availability": "Uses only current/prior native close rows; bar completion and first availability remain unverified.",
        },
        {
            "feature_id": FEATURES[1],
            "hypothesis_id": "P83-MKT-H2",
            "formula": "mean(1[sign(r_i)=sign(r_(i-1))]), over 20 adjacent transitions ending at t; zero-return transitions are missing",
            "lookback_transitions": 20,
            "required_closes": 22,
            "distinct_from": ["price_directional_balance_20", "return_autocorrelation_1_60"],
            "missing_policy": "NaN unless all 20 transitions have two finite, nonzero returns.",
            "availability": "Uses only current/prior native close rows; bar completion and first availability remain unverified.",
        },
        {
            "feature_id": FEATURES[2],
            "hypothesis_id": "P83-MKT-H3",
            "formula": "sum(two largest |r_i|) / sum(|r_i|), i=t-19..t",
            "lookback_returns": 20,
            "required_closes": 21,
            "distinct_from": ["absolute_return_q95_60", "return_excess_kurtosis_60"],
            "missing_policy": "NaN unless all 20 returns are finite and total absolute return is positive.",
            "availability": "Uses only current/prior native close rows; bar completion and first availability remain unverified.",
        },
    ]


def build_market_candidates(bars: pd.DataFrame, *, window: int = WINDOW, top_k: int = TOP_K) -> pd.DataFrame:
    """Build three trailing-close distribution/persistence features per symbol.

    ``bars`` must include ``symbol``, ``trade_date`` and ``close``. Rows are
    returned in original order/index. Source-invalid rows propagate missing
    values into every window that depends on them.
    """
    if window != 20 or top_k != 2:
        raise ValueError("Phase 83 candidate contract freezes window=20 and top_k=2")
    required = {"symbol", "trade_date", "close"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"bars missing required columns: {sorted(missing)}")
    if not bars.index.is_unique:
        raise ValueError("input index must be unique")
    if bars["symbol"].isna().any():
        raise ValueError("symbol must be present for every row")
    dates = pd.to_datetime(bars["trade_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("trade_date must contain valid timestamps")

    close = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(close) & (close > 0)
    if "price_status" in bars:
        status = bars["price_status"].astype("string")
        if (~status.isin(("observed", "invalid_close", "missing"))).any():
            raise ValueError("price_status contains an unsupported value")
        valid &= status.eq("observed").to_numpy()
    if "ohlc_valid" in bars:
        flag = bars["ohlc_valid"].map({True: True, False: False, "true": True, "false": False})
        if flag.isna().any():
            raise ValueError("ohlc_valid must contain boolean values")
        valid &= flag.to_numpy(dtype=bool)
    close = np.where(valid, close, np.nan)

    result = pd.DataFrame(np.nan, index=bars.index, columns=FEATURES, dtype=float)
    groups = bars.groupby("symbol", sort=False, dropna=False).indices.values()
    for positions in groups:
        positions = np.asarray(positions, dtype=int)
        group_dates = dates.iloc[positions]
        if group_dates.duplicated().any() or not group_dates.is_monotonic_increasing:
            raise ValueError("trade_date must be strictly increasing and unique within each symbol")
        returns = pd.Series(np.log(close[positions]), dtype=float).diff()
        down = returns.clip(upper=0).pow(2)
        up = returns.clip(lower=0).pow(2)
        down_sum = down.rolling(window, min_periods=window).sum()
        up_sum = up.rolling(window, min_periods=window).sum()
        semivariance_ratio = np.log(down_sum.div(up_sum.where(up_sum > 0))).where(down_sum > 0)

        signs = np.sign(returns)
        previous_sign = signs.shift(1)
        transition_valid = signs.ne(0) & previous_sign.ne(0) & signs.notna() & previous_sign.notna()
        transition_same = signs.eq(previous_sign).where(transition_valid)
        persistence = transition_same.rolling(window, min_periods=window).mean()

        absolute = returns.abs()
        def top_share(sample: np.ndarray) -> float:
            total = sample.sum()
            if not np.isfinite(total) or total <= 0:
                return np.nan
            return float(np.partition(sample, len(sample) - top_k)[-top_k:].sum() / total)
        top2_share = absolute.rolling(window, min_periods=window).apply(top_share, raw=True)

        result.iloc[positions, result.columns.get_loc(FEATURES[0])] = semivariance_ratio.to_numpy()
        result.iloc[positions, result.columns.get_loc(FEATURES[1])] = persistence.to_numpy()
        result.iloc[positions, result.columns.get_loc(FEATURES[2])] = top2_share.to_numpy()
    result.attrs["availability_class"] = "HISTORICAL_DESCRIPTIVE_ONLY"
    result.attrs["feature_definitions"] = feature_definitions()
    return result
