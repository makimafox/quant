"""COT and gold-silver descriptive candidate transforms for Phase 83.

All outputs inherit source availability limitations. These transforms are
strictly within-source and never create an empirical target or model input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COT_REQUIRED = {
    "commodity", "market_name", "report_date", "open_interest",
    "comm_long", "comm_short", "net_speculative_position", "source",
}
MARKET_REQUIRED = {"symbol", "trade_date", "close", "price_status"}


def build_cot_candidates(observations: pd.DataFrame) -> pd.DataFrame:
    """Create 4-report commercial-pressure change and prior-52-report extreme.

    No publication or historical decision-time availability is inferred from
    report_date/ingested_at. Candidate outputs are descriptive only.
    """
    missing = COT_REQUIRED - set(observations.columns)
    if missing:
        raise ValueError(f"COT source missing columns: {sorted(missing)}")
    frame = observations.copy()
    frame["report_date"] = pd.to_datetime(frame["report_date"], errors="raise")
    if frame.duplicated(["commodity", "market_name", "report_date"]).any():
        raise ValueError("duplicate COT instrument/report date")
    frame = frame.sort_values(["commodity", "market_name", "report_date"]).reset_index(drop=True)
    oi = pd.to_numeric(frame["open_interest"], errors="coerce").where(lambda x: x.gt(0))
    comm_long = pd.to_numeric(frame["comm_long"], errors="coerce")
    comm_short = pd.to_numeric(frame["comm_short"], errors="coerce")
    spec_net = pd.to_numeric(frame["net_speculative_position"], errors="coerce")
    frame["_commercial_net_share"] = (comm_long - comm_short).div(oi)
    frame["_speculative_net_share"] = spec_net.div(oi)
    grouped = frame.groupby(["commodity", "market_name"], sort=False, dropna=False)
    frame["cot_commercial_net_share_change_4reports"] = grouped["_commercial_net_share"].diff(4)

    def prior_robust_z(series: pd.Series) -> pd.Series:
        past = series.shift(1)
        median = past.rolling(52, min_periods=52).median()
        # Recompute MAD around each trailing median without using the current row.
        # A rolling apply makes each scale explicitly use only the preceding 52.
        def mad_of_window(values: np.ndarray) -> float:
            center = np.median(values)
            return float(np.median(np.abs(values - center)))
        prior_mad = past.rolling(52, min_periods=52).apply(mad_of_window, raw=True)
        scale = 1.4826 * prior_mad
        return (series - median).div(scale.where(scale.gt(0)))

    frame["cot_speculative_share_robust_z_prior52"] = (
        frame.groupby(["commodity", "market_name"], sort=False, dropna=False)["_speculative_net_share"]
        .transform(prior_robust_z)
    )
    return frame[[
        "commodity", "market_name", "report_date", "source",
        "cot_commercial_net_share_change_4reports",
        "cot_speculative_share_robust_z_prior52",
    ]].assign(availability_status="DESCRIPTIVE_ONLY_AVAILABILITY_UNVERIFIED")


def build_gold_silver_correlation(observations: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Trailing Pearson correlation of gold/silver returns on exact common dates."""
    missing = MARKET_REQUIRED - set(observations.columns)
    if missing:
        raise ValueError(f"market source missing columns: {sorted(missing)}")
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError("window must be an integer >= 2")
    frame = observations.loc[observations["symbol"].isin(["XAUUSD", "XAGUSD"])].copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="raise")
    if frame.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("duplicate symbol/trade_date market row")
    frame = frame.loc[frame["price_status"].astype(str).eq("observed")]
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    if (frame["close"].dropna() <= 0).any():
        raise ValueError("observed closes must be positive")
    prices = frame.pivot(index="trade_date", columns="symbol", values="close").sort_index()
    if not {"XAUUSD", "XAGUSD"}.issubset(prices.columns):
        raise ValueError("both XAUUSD and XAGUSD are required")
    prices = prices[["XAUUSD", "XAGUSD"]].dropna()
    returns = np.log(prices).diff()
    corr = returns["XAUUSD"].rolling(window, min_periods=window).corr(returns["XAGUSD"])
    return pd.DataFrame({
        "trade_date": corr.index,
        "xau_xag_return_correlation_60": corr.to_numpy(),
        "availability_status": "DESCRIPTIVE_ONLY_SYNCHRONIZED_AVAILABILITY_UNVERIFIED",
    })
