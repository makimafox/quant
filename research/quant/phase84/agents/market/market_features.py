"""Causal-in-row-order descriptive market transforms for Phase 84.

The output describes stored observations. It is not PIT validated because the
warehouse does not establish historical completed-bar/first-availability time.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

WINDOWS = (5, 20, 60)
FEATURES = [
    "log_return_1", "log_return_lag_1", "log_return_lag_5", "log_return_lag_20",
    "momentum_5", "momentum_20", "momentum_60",
    "realized_volatility_5", "realized_volatility_20", "realized_volatility_60",
    "volatility_regime_log_20_60",
    "price_path_efficiency_5", "price_path_efficiency_20",
    "price_directional_balance_5", "price_directional_balance_20",
    "range_expansion_log_5v20", "range_expansion_log_20v60",
]


def feature_definitions() -> list[dict[str, Any]]:
    defs = []
    common = {
        "dataset_id": "public.market_prices", "availability_status": "HISTORICAL_DESCRIPTIVE_ONLY",
        "predictive_eligible": False,
        "availability_rule": "Uses current and/or trailing stored rows; trade_date does not verify bar completion or first availability.",
        "missing_value_policy": "NaN until the complete finite dependency window is available; no imputation or cross-gap bridging.",
    }
    details = {
        "log_return_1": ("ln(close_t/close_(t-1))", 1, 2, ["close", "price_status"]),
        "log_return_lag_1": ("r_(t-1)", 2, 3, ["close", "price_status"]),
        "log_return_lag_5": ("r_(t-5)", 6, 7, ["close", "price_status"]),
        "log_return_lag_20": ("r_(t-20)", 21, 22, ["close", "price_status"]),
        "momentum_5": ("sum(r_i, i=t-4..t)", 5, 6, ["close", "price_status"]),
        "momentum_20": ("sum(r_i, i=t-19..t)", 20, 21, ["close", "price_status"]),
        "momentum_60": ("sum(r_i, i=t-59..t)", 60, 61, ["close", "price_status"]),
        "realized_volatility_5": ("sqrt(sum(r_i^2, i=t-4..t))", 5, 6, ["close", "price_status"]),
        "realized_volatility_20": ("sqrt(sum(r_i^2, i=t-19..t))", 20, 21, ["close", "price_status"]),
        "realized_volatility_60": ("sqrt(sum(r_i^2, i=t-59..t))", 60, 61, ["close", "price_status"]),
        "volatility_regime_log_20_60": ("ln(RV20_t/RV60_t)", 60, 61, ["close", "price_status"]),
        "price_path_efficiency_5": ("abs(sum(r_i,i=t-4..t))/sum(abs(r_i),i=t-4..t)", 5, 6, ["close", "price_status"]),
        "price_path_efficiency_20": ("abs(sum(r_i,i=t-19..t))/sum(abs(r_i),i=t-19..t)", 20, 21, ["close", "price_status"]),
        "price_directional_balance_5": ("mean(sign(r_i),i=t-4..t)", 5, 6, ["close", "price_status"]),
        "price_directional_balance_20": ("mean(sign(r_i),i=t-19..t)", 20, 21, ["close", "price_status"]),
        "range_expansion_log_5v20": ("ln(mean(q[t-4:t])/mean(q[t-24:t-5]))", 24, 25, ["high", "low", "price_status", "ohlc_valid"]),
        "range_expansion_log_20v60": ("ln(mean(q[t-19:t])/mean(q[t-79:t-20]))", 79, 80, ["high", "low", "price_status", "ohlc_valid"]),
    }
    for fid, (formula, lookback, history, cols) in details.items():
        family = (
            "P84-MKT-H1" if fid.startswith("log_return") else
            "P84-MKT-H2" if fid.startswith("momentum") else
            "P84-MKT-H3" if fid.startswith(("realized_volatility", "volatility_regime")) else
            "P84-MKT-H4" if fid.startswith(("price_path_efficiency", "price_directional_balance")) else
            "P84-MKT-H5"
        )
        defs.append({**common, "feature_id": fid, "source_columns": ["symbol", "trade_date", *cols],
                     "formula": formula, "lookback": lookback, "required_history": history,
                     "hypothesis_id": family,
                     "units": "log return" if fid.startswith(("log_return", "momentum")) else "dimensionless"})
    return defs


def build_market_features(bars: pd.DataFrame) -> pd.DataFrame:
    required = {"symbol", "trade_date", "close", "price_status", "high", "low", "ohlc_valid"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"bars missing required columns: {sorted(missing)}")
    if not bars.index.is_unique:
        raise ValueError("input index must be unique")
    work = bars.copy()
    work["trade_date"] = pd.to_datetime(work["trade_date"], errors="coerce")
    if work["trade_date"].isna().any() or work["symbol"].isna().any():
        raise ValueError("symbol and trade_date must be present")
    if work.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("symbol/trade_date keys must be unique")
    if not work.equals(work.sort_values(["symbol", "trade_date"], kind="stable")):
        raise ValueError("input must be sorted by symbol, trade_date")

    outputs = []
    for symbol, g in work.groupby("symbol", sort=False):
        close = pd.to_numeric(g["close"], errors="coerce").astype(float)
        close = close.where(g["price_status"].eq("observed"))
        if (close.dropna() <= 0).any():
            raise ValueError("observed close values must be positive")
        r = np.log(close).diff()
        q = np.log(pd.to_numeric(g["high"], errors="coerce") / pd.to_numeric(g["low"], errors="coerce"))
        valid_ohlc = g["price_status"].eq("observed") & g["ohlc_valid"].eq(True)
        q = q.where(valid_ohlc & np.isfinite(q) & (q > 0))
        f = pd.DataFrame(index=g.index)
        f["log_return_1"] = r
        for lag in (1, 5, 20):
            f[f"log_return_lag_{lag}"] = r.shift(lag)
        for n in WINDOWS:
            rr = r.rolling(n, min_periods=n)
            momentum = rr.sum()
            rv = rr.apply(lambda x: float(np.sqrt(np.square(x).sum())), raw=True)
            path = rr.apply(lambda x: float(np.abs(x).sum()), raw=True)
            f[f"momentum_{n}"] = momentum
            f[f"realized_volatility_{n}"] = rv
            if n in (5, 20):
                f[f"price_path_efficiency_{n}"] = momentum.abs().div(path.where(path > 0))
                f[f"price_directional_balance_{n}"] = rr.apply(lambda x: float(np.sign(x).mean()), raw=True)
        f["volatility_regime_log_20_60"] = np.log(
            f["realized_volatility_20"].div(f["realized_volatility_60"].where(f["realized_volatility_60"] > 0))
        )
        for recent, prior in ((5, 20), (20, 60)):
            prior_end_offset = recent
            recent_mean = q.rolling(recent, min_periods=recent).mean()
            prior_mean = q.shift(prior_end_offset).rolling(prior, min_periods=prior).mean()
            f[f"range_expansion_log_{recent}v{prior}"] = np.log(
                recent_mean.div(prior_mean.where(prior_mean > 0))
            )
        f.insert(0, "trade_date", g["trade_date"])
        f.insert(0, "symbol", symbol)
        outputs.append(f)
    result = pd.concat(outputs).sort_index()
    return result.loc[:, ["symbol", "trade_date", *FEATURES]].reset_index(drop=True)
