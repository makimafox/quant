"""Phase84 COT and cross-asset descriptive candidate transforms.

Only trailing/current-or-past rows are used. Report/publication and bar clocks
are not inferred from date labels; outputs are descriptive candidates only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COT_REQUIRED = {
    "commodity", "market_name", "report_date", "open_interest", "source",
    "comm_long", "comm_short", "net_speculative_position", "noncomm_long",
    "noncomm_short", "noncomm_spread", "nonreportable_long", "nonreportable_short",
}
MARKET_REQUIRED = {"symbol", "trade_date", "close", "price_status"}


def build_cot_candidates(observations: pd.DataFrame) -> pd.DataFrame:
    """Build within-report-series positioning levels, changes and extremes."""
    missing = COT_REQUIRED - set(observations.columns)
    if missing:
        raise ValueError(f"COT source missing columns: {sorted(missing)}")
    x = observations.copy()
    x["report_date"] = pd.to_datetime(x["report_date"], errors="raise")
    keys = ["commodity", "market_name"]
    if x.duplicated(keys + ["report_date"]).any():
        raise ValueError("duplicate COT instrument/report date")
    x = x.sort_values(keys + ["report_date"]).reset_index(drop=True)
    oi = pd.to_numeric(x["open_interest"], errors="coerce").where(lambda s: s.gt(0))
    comm = (pd.to_numeric(x["comm_long"], errors="coerce") - pd.to_numeric(x["comm_short"], errors="coerce")) / oi
    spec = (pd.to_numeric(x["noncomm_long"], errors="coerce") - pd.to_numeric(x["noncomm_short"], errors="coerce")) / oi
    if "net_speculative_position" in x:
        stored_net = pd.to_numeric(x["net_speculative_position"], errors="coerce") / oi
        # Source variable convention is preserved, and difference is surfaced for review.
        x["cot_stored_vs_recomputed_spec_share"] = stored_net - spec
    nr = (pd.to_numeric(x["nonreportable_long"], errors="coerce") - pd.to_numeric(x["nonreportable_short"], errors="coerce")) / oi
    spread = pd.to_numeric(x["noncomm_spread"], errors="coerce") / oi
    grouped = x.groupby(keys, sort=False, dropna=False)
    x["cot_commercial_net_share"] = comm
    x["cot_noncommercial_net_share"] = spec
    x["cot_nonreportable_net_share"] = nr
    x["cot_noncommercial_spread_share"] = spread
    x["cot_spec_minus_commercial_share"] = spec - comm
    x["cot_commercial_net_share_change_4reports"] = grouped["cot_commercial_net_share"].diff(4)
    x["cot_noncommercial_net_share_change_4reports"] = grouped["cot_noncommercial_net_share"].diff(4)
    # Acceleration is change in 4-report deltas, separated by four reports.
    x["cot_noncommercial_share_acceleration_4reports"] = grouped["cot_noncommercial_net_share_change_4reports"].diff(4)
    x["cot_nonreportable_net_share_change_4reports"] = grouped["cot_nonreportable_net_share"].diff(4)

    def robust_prior_z(series: pd.Series, window: int = 52) -> pd.Series:
        past = series.shift(1)
        med = past.rolling(window, min_periods=window).median()
        mad = past.rolling(window, min_periods=window).apply(
            lambda z: float(np.median(np.abs(z - np.median(z)))), raw=True
        )
        denom = (1.4826 * mad).where(lambda s: s.gt(0))
        return (series - med) / denom

    x["cot_noncommercial_share_robust_z_prior52"] = grouped["cot_noncommercial_net_share"].transform(robust_prior_z)
    x["cot_commercial_share_robust_z_prior52"] = grouped["cot_commercial_net_share"].transform(robust_prior_z)
    cols = [
        "commodity", "market_name", "report_date", "source",
        "cot_commercial_net_share", "cot_noncommercial_net_share", "cot_nonreportable_net_share",
        "cot_noncommercial_spread_share", "cot_spec_minus_commercial_share",
        "cot_commercial_net_share_change_4reports", "cot_noncommercial_net_share_change_4reports",
        "cot_noncommercial_share_acceleration_4reports", "cot_nonreportable_net_share_change_4reports",
        "cot_noncommercial_share_robust_z_prior52", "cot_commercial_share_robust_z_prior52",
        "cot_stored_vs_recomputed_spec_share",
    ]
    return x[cols].assign(availability_status="DESCRIPTIVE_ONLY_PUBLICATION_AVAILABILITY_UNVERIFIED")


def build_cross_asset_candidates(observations: pd.DataFrame) -> pd.DataFrame:
    """Create exact-date XAU/XAG relative return and rolling dependence features."""
    missing = MARKET_REQUIRED - set(observations.columns)
    if missing:
        raise ValueError(f"market source missing columns: {sorted(missing)}")
    x = observations.loc[observations["symbol"].isin(["XAUUSD", "XAGUSD"])].copy()
    x["trade_date"] = pd.to_datetime(x["trade_date"], errors="raise")
    if x.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("duplicate symbol/trade_date market row")
    x = x.loc[x["price_status"].astype(str).eq("observed")]
    x["close"] = pd.to_numeric(x["close"], errors="coerce")
    if (x["close"].dropna() <= 0).any():
        raise ValueError("observed closes must be positive")
    px = x.pivot(index="trade_date", columns="symbol", values="close").sort_index()
    if not {"XAUUSD", "XAGUSD"}.issubset(px.columns):
        raise ValueError("both XAUUSD and XAGUSD are required")
    px = px[["XAUUSD", "XAGUSD"]].dropna()
    ret = np.log(px).diff()
    relative = ret["XAUUSD"] - ret["XAGUSD"]
    out = pd.DataFrame(index=px.index)
    out["xau_minus_xag_log_return"] = relative
    for h in (5, 20):
        out[f"xau_minus_xag_cumulative_log_return_{h}"] = np.log(px["XAUUSD"] / px["XAUUSD"].shift(h)) - np.log(px["XAGUSD"] / px["XAGUSD"].shift(h))
    out["xau_xag_return_correlation_20"] = ret["XAUUSD"].rolling(20, min_periods=20).corr(ret["XAGUSD"])
    out["xau_xag_return_correlation_60"] = ret["XAUUSD"].rolling(60, min_periods=60).corr(ret["XAGUSD"])
    out["xau_minus_xag_volatility_20"] = ret["XAUUSD"].rolling(20, min_periods=20).std(ddof=1) - ret["XAGUSD"].rolling(20, min_periods=20).std(ddof=1)
    out["xau_xag_relative_price_log_ratio"] = np.log(px["XAUUSD"] / px["XAGUSD"])
    out.index.name = "trade_date"
    return out.reset_index().assign(availability_status="DESCRIPTIVE_ONLY_SYNCHRONIZED_BAR_AVAILABILITY_UNVERIFIED")
