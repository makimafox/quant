"""Native-frequency descriptive dynamics for internal macro series.

The warehouse stores observation dates but no source release or vintage clock.
These transforms describe stored native observations and are not PIT inputs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


AVAILABILITY_CLASS = "HISTORICAL_DESCRIPTIVE_ONLY"
DEFAULT_WINDOW = 20
SUPPORTED_SERIES = {"DFF", "DFII10", "CPIAUCSL"}


def feature_definitions(window: int = DEFAULT_WINDOW) -> list[dict[str, Any]]:
    """Return explicit contracts for three nonduplicate macro dynamics."""
    _validate_window(window)
    common = [
        "series_id",
        "obs_date",
        "source_obs_date",
        "value",
        "value_status",
        "source",
        "ingested_at",
    ]
    return [
        {
            "feature_id": "macro_change_acceleration",
            "dataset_id": "public.macro_indicators",
            "source_columns": common,
            "formula": {
                "DFF": "(value_t-value_(t-1)) - (value_(t-1)-value_(t-2))",
                "DFII10": "(value_t-value_(t-1)) - (value_(t-1)-value_(t-2))",
                "CPIAUCSL": "(value_t/value_(t-1)-1) - (value_(t-1)/value_(t-2)-1), consecutive months",
            },
            "lookback": 2,
            "required_history": 3,
            "availability_rule": "Current and two prior native stored rows; CPI requires consecutive calendar months. No release/vintage clock is available.",
            "missing_value_policy": "NaN unless both adjacent native changes are finite; no filling across source nulls or CPI month gaps.",
            "hypothesis_id": "DESCRIPTIVE-MACRO-CHANGE-ACCELERATION",
            "version": "1.0.0",
            "availability_status": AVAILABILITY_CLASS,
        },
        {
            "feature_id": f"macro_change_directional_balance_{window}",
            "dataset_id": "public.macro_indicators",
            "source_columns": common,
            "formula": f"mean(sign(native_change_i), i=t-{window - 1}..t); CPI native_change is adjacent-month percent change",
            "lookback": window,
            "required_history": window + 1,
            "availability_rule": "Trailing native observation changes through the current observation; no release/vintage clock is available.",
            "missing_value_policy": f"NaN unless {window} consecutive finite native changes exist; no filling across source nulls or CPI month gaps.",
            "hypothesis_id": "DESCRIPTIVE-MACRO-CHANGE-DIRECTION-PERSISTENCE",
            "version": "1.0.0",
            "availability_status": AVAILABILITY_CLASS,
        },
        {
            "feature_id": f"macro_change_volatility_{window}",
            "dataset_id": "public.macro_indicators",
            "source_columns": common,
            "formula": f"population_std(native_change_i, i=t-{window - 1}..t); CPI native_change is adjacent-month percent change",
            "lookback": window,
            "required_history": window + 1,
            "availability_rule": "Trailing native observation changes through the current observation; no release/vintage clock is available.",
            "missing_value_policy": f"NaN unless {window} consecutive finite native changes exist; no filling across source nulls or CPI month gaps.",
            "hypothesis_id": "DESCRIPTIVE-MACRO-CHANGE-DISPERSION",
            "version": "1.0.0",
            "availability_status": AVAILABILITY_CLASS,
        },
    ]


def build_macro_dynamics_features(
    observations: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
) -> pd.DataFrame:
    """Compute acceleration, direction persistence, and change dispersion.

    DFF and DFII10 changes use adjacent stored observations, as in the Phase 67
    native-change contract. CPI changes require adjacent calendar months.
    All rolling features use only current and earlier native rows; missing rows
    invalidate dependent differences and windows rather than being imputed.
    Input order and index are preserved.
    """
    _validate_window(window)
    required = {
        "series_id",
        "obs_date",
        "source_obs_date",
        "value",
        "value_status",
        "source",
        "ingested_at",
    }
    missing = required.difference(observations.columns)
    if missing:
        raise ValueError(
            f"macro observations missing required columns: {sorted(missing)}"
        )
    if not observations.index.is_unique:
        raise ValueError("input index must be unique to preserve row identity")

    dates = pd.to_datetime(observations["obs_date"], errors="coerce")
    source_dates = pd.to_datetime(observations["source_obs_date"], errors="coerce")
    if dates.isna().any() or not source_dates.reset_index(drop=True).equals(
        dates.reset_index(drop=True)
    ):
        raise ValueError(
            "source_obs_date must equal valid obs_date; it is not an availability timestamp"
        )
    series = observations["series_id"].astype("string")
    if series.isna().any() or not set(series.astype(str)).issubset(SUPPORTED_SERIES):
        raise ValueError("series_id must contain supported macro series only")
    value = pd.to_numeric(observations["value"], errors="coerce")
    if (observations["value"].notna() & value.isna()).any() or np.isinf(
        value.dropna().to_numpy(dtype=float)
    ).any():
        raise ValueError("non-missing macro values must be finite numeric values")
    expected_status = value.isna().map({True: "source_missing", False: "observed"})
    if (
        not observations["value_status"]
        .astype(str)
        .reset_index(drop=True)
        .equals(expected_status.reset_index(drop=True))
    ):
        raise ValueError("value_status must match observed/source_missing value state")

    changes = np.full(len(observations), np.nan, dtype=float)
    acceleration = np.full(len(observations), np.nan, dtype=float)
    direction = np.full(len(observations), np.nan, dtype=float)
    dispersion = np.full(len(observations), np.nan, dtype=float)
    numeric = value.to_numpy(dtype=float, na_value=np.nan)
    groups = observations.groupby(
        "series_id", sort=False, dropna=False
    ).indices.values()
    for positions in groups:
        pos = np.asarray(positions, dtype=int)
        group_dates = dates.iloc[pos]
        if group_dates.duplicated().any() or not group_dates.is_monotonic_increasing:
            raise ValueError(
                "obs_date must be strictly increasing and unique within each series"
            )

        vals = numeric[pos]
        change = np.full(len(pos), np.nan, dtype=float)
        previous = np.roll(vals, 1)
        previous[0] = np.nan
        observed_pair = np.isfinite(vals) & np.isfinite(previous)
        series_id = str(observations["series_id"].iloc[pos[0]])
        if series_id == "CPIAUCSL":
            month = (
                group_dates.dt.year.to_numpy() * 12 + group_dates.dt.month.to_numpy()
            )
            adjacent = np.diff(month, prepend=-1) == 1
            valid = observed_pair & adjacent & (previous != 0)
            change[valid] = vals[valid] / previous[valid] - 1.0
        else:
            change[observed_pair] = vals[observed_pair] - previous[observed_pair]

        accel = np.full(len(pos), np.nan, dtype=float)
        prev_change = np.roll(change, 1)
        prev_change[0] = np.nan
        valid_accel = np.isfinite(change) & np.isfinite(prev_change)
        accel[valid_accel] = change[valid_accel] - prev_change[valid_accel]

        change_series = pd.Series(change, dtype=float)
        dir_values = (
            np.sign(change_series).rolling(window, min_periods=window).mean().to_numpy()
        )
        vol_values = (
            change_series.rolling(window, min_periods=window).std(ddof=0).to_numpy()
        )
        changes[pos] = change
        acceleration[pos] = accel
        direction[pos] = dir_values
        dispersion[pos] = vol_values

    return pd.DataFrame(
        {
            "dataset_id": "public.macro_indicators",
            "series_id": observations["series_id"].to_numpy(),
            "obs_date": dates.to_numpy(),
            "source_obs_date": source_dates.to_numpy(),
            "source": observations["source"].to_numpy(),
            "ingested_at": observations["ingested_at"].to_numpy(),
            "macro_change_acceleration": acceleration,
            f"macro_change_directional_balance_{window}": direction,
            f"macro_change_volatility_{window}": dispersion,
            "feature_version": "1.0.0",
            "availability_status": AVAILABILITY_CLASS,
        },
        index=observations.index,
    )


def _validate_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer")
