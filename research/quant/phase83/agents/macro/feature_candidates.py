"""Descriptive Phase 83 macro candidates on one frozen native-frequency cohort.

These functions do not construct targets or read the warehouse. Observation
labels do not prove release, revision, or first-availability timing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SUPPORTED = {"DFF", "DFII10", "CPIAUCSL"}
RATE_WINDOW = 60


def build_macro_candidates(observations: pd.DataFrame, *, rate_window: int = RATE_WINDOW) -> pd.DataFrame:
    required = {"series_id", "obs_date", "value", "value_status", "source", "ingested_at"}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError(f"missing macro columns: {sorted(missing)}")
    if isinstance(rate_window, bool) or not isinstance(rate_window, int) or rate_window < 2:
        raise ValueError("rate_window must be an integer >= 2")
    frame = observations.copy()
    if frame["series_id"].isna().any() or not set(frame.series_id.astype(str)).issubset(SUPPORTED):
        raise ValueError("unexpected or missing macro series_id")
    frame["obs_date"] = pd.to_datetime(frame.obs_date, errors="coerce")
    if frame.obs_date.isna().any():
        raise ValueError("obs_date must be valid")
    frame["value"] = pd.to_numeric(frame.value, errors="coerce")
    if (observations.value.notna() & frame.value.isna()).any() or np.isinf(frame.value.dropna().to_numpy(dtype=float)).any():
        raise ValueError("nonmissing value entries must be finite numeric values")
    expected = frame.value.isna().map({True: "source_missing", False: "observed"})
    if not observations.value_status.astype(str).reset_index(drop=True).equals(expected.astype(str).reset_index(drop=True)):
        raise ValueError("value_status must match source nullness")
    if frame.duplicated(["series_id", "obs_date"]).any():
        raise ValueError("duplicate series/date rows")
    frame = frame.sort_values(["series_id", "obs_date"], kind="stable").reset_index(drop=True)
    frame["macro_cpi_yoy_12"] = np.nan
    frame["macro_level_zscore_prior_60"] = np.nan
    frame["macro_real_yield_minus_fed_funds"] = np.nan

    for series, group in frame.groupby("series_id", sort=False):
        idx = group.index.to_numpy()
        values = group.value.astype(float)
        if series == "CPIAUCSL":
            dates = group.obs_date
            month = dates.dt.year * 12 + dates.dt.month
            contiguous = month.diff().eq(1)
            window_ok = contiguous.rolling(12, min_periods=12).sum().eq(12)
            finite = values.notna().rolling(13, min_periods=13).sum().eq(13)
            valid = window_ok & finite & values.gt(0) & values.shift(12).gt(0)
            yoy = (values / values.shift(12) - 1.0).where(valid)
            frame.loc[idx, "macro_cpi_yoy_12"] = yoy.to_numpy()
        else:
            past = values.shift(1)
            mean = past.rolling(rate_window, min_periods=rate_window).mean()
            sd = past.rolling(rate_window, min_periods=rate_window).std(ddof=0)
            z = ((values - mean) / sd).where(sd.gt(0))
            frame.loc[idx, "macro_level_zscore_prior_60"] = z.to_numpy()

    # Exact observation-date pairing only; never carry or backward-fill either series.
    rates = frame[frame.series_id.isin(["DFF", "DFII10"])].pivot(
        index="obs_date", columns="series_id", values="value"
    )
    if {"DFF", "DFII10"}.issubset(rates.columns):
        spread = (rates["DFII10"] - rates["DFF"]).dropna()
        spread_map = spread.to_dict()
        eligible = frame.series_id.isin(["DFF", "DFII10"])
        frame.loc[eligible, "macro_real_yield_minus_fed_funds"] = frame.loc[eligible, "obs_date"].map(spread_map)

    frame["obs_date"] = frame.obs_date.dt.strftime("%Y-%m-%d")
    frame["availability_class"] = "HISTORICAL_DESCRIPTIVE_ONLY"
    return frame


HYPOTHESES = [
    {
        "feature_id": "macro_cpi_yoy_12",
        "hypothesis": "Year-over-year CPI inflation may capture persistent inflation regimes beyond native one-period CPI changes.",
        "formula": "CPI_t / CPI_(t-12) - 1; require 13 consecutive finite monthly observations.",
        "series": ["CPIAUCSL"],
        "frequency": "Monthly stored observations",
        "required_history": 13,
        "availability_assumption": "Uses CPI observation dates only; no release or vintage timing is verified. Candidate is descriptive, not prediction-time eligible.",
        "proposed_lag_for_assumption_dependent_research": "At least one completed monthly observation after obs_date; this is a modeling assumption, not verified publication timing.",
    },
    {
        "feature_id": "macro_level_zscore_prior_60",
        "hypothesis": "Current policy-rate and real-yield levels relative to their prior 60 native observations may describe rate regimes.",
        "formula": "(x_t - mean(x_(t-60:t-1))) / population_std(x_(t-60:t-1)); no value if prior scale is zero.",
        "series": ["DFF", "DFII10"],
        "frequency": "Native stored observations, daily-like; exact native row count rather than calendar-day window",
        "required_history": 61,
        "availability_assumption": "The current observation label does not establish release/first availability. Trailing scale excludes the current observation.",
        "proposed_lag_for_assumption_dependent_research": "At least one subsequent native stored observation; numeric offset does not prove availability.",
    },
    {
        "feature_id": "macro_real_yield_minus_fed_funds",
        "hypothesis": "The exact-date spread between the 10-year real yield and federal funds rate may summarize long-real-yield versus short-nominal-policy-rate conditions.",
        "formula": "DFII10_t - DFF_t, only when both stored series contain a finite value on the same obs_date.",
        "series": ["DFII10", "DFF"],
        "frequency": "Exact common observation-date pairs, no as-of carry",
        "required_history": 1,
        "availability_assumption": "Same observation date is not proof of synchronized publication or availability; this descriptive spread is not a canonical nominal-real breakeven spread.",
        "proposed_lag_for_assumption_dependent_research": "At least one subsequent native observation for each component; use the later component availability if verified, otherwise exclude from PIT claims.",
    },
]
