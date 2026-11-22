"""Native-frequency descriptive transforms for macro and COT observations.

The warehouse stores reference/report dates, not source publication times or
revision vintages. These transforms are therefore explicitly historical
descriptive outputs and must not be joined to a historical market origin as if
they were point-in-time available.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


AVAILABILITY_CLASS = "HISTORICAL_DESCRIPTIVE_ONLY"
FEATURE_DEFINITIONS: dict[str, dict[str, Any]] = {
    "macro_native_change": {
        "feature_id": "macro_native_change",
        "dataset_id": "public.macro_indicators",
        "source_columns": [
            "series_id",
            "obs_date",
            "source_obs_date",
            "value",
            "value_status",
            "source",
            "ingested_at",
        ],
        "formula": {
            "DFF": "value_t - value_(t-1), adjacent stored native observations",
            "DFII10": "value_t - value_(t-1), adjacent stored native observations",
            "CPIAUCSL": "value_t / value_(t-1) - 1, adjacent observed months only",
        },
        "lookback": 1,
        "required_history": 2,
        "frequency": "native frequency per series; daily-like for DFF/DFII10, monthly for CPIAUCSL",
        "availability_rule": "Observation/reference date only; no release, vintage, or first-available clock is stored.",
        "missing_value_policy": "Preserve source-null rows and NaN warmup; do not bridge a null or date gap; CPI requires adjacent calendar months.",
        "hypothesis_id": "H46-MACRO-NATIVE-CHANGE",
        "version": "1.0.0",
        "availability_class": AVAILABILITY_CLASS,
        "research_status": "REUSED_DESCRIPTIVE_TRANSFORM; not PIT-valid or predictive-ready",
    },
    "cot_net_position_change": {
        "feature_id": "cot_net_position_change",
        "dataset_id": "public.cot_positioning",
        "source_columns": [
            "commodity",
            "report_date",
            "net_speculative_position",
            "source",
            "ingested_at",
        ],
        "formula": "net_speculative_position_t - net_speculative_position_(t-1), adjacent stored GOLD report rows",
        "lookback": 1,
        "required_history": 2,
        "frequency": "native COT report-row frequency",
        "availability_rule": "CFTC report date only; no publication, vintage, or first-available clock is stored.",
        "missing_value_policy": "Preserve missing positions and NaN warmup; never carry values forward.",
        "hypothesis_id": "H46-3",
        "version": "1.0.0",
        "availability_class": AVAILABILITY_CLASS,
        "research_status": "REUSED_BLOCKED_CANDIDATE_TRANSFORM; descriptive only, not PIT-valid or predictive-ready",
    },
    "cot_net_position_share": {
        "feature_id": "cot_net_position_share",
        "dataset_id": "public.cot_positioning",
        "source_columns": [
            "commodity",
            "report_date",
            "net_speculative_position",
            "open_interest",
            "source",
            "ingested_at",
        ],
        "formula": "net_speculative_position_t / open_interest_t",
        "lookback": 0,
        "required_history": 1,
        "frequency": "native COT report-row frequency",
        "availability_rule": "CFTC report date only; no publication, vintage, or first-available clock is stored.",
        "missing_value_policy": "Preserve missing inputs; zero or negative open interest yields NaN; never carry values forward.",
        "hypothesis_id": "H46-3",
        "version": "1.0.0",
        "availability_class": AVAILABILITY_CLASS,
        "research_status": "REUSED_BLOCKED_CANDIDATE_TRANSFORM; descriptive only, not PIT-valid or predictive-ready",
    },
}


def _dates(
    frame: pd.DataFrame, column: str, group_column: str
) -> tuple[pd.Series, dict[Any, np.ndarray]]:
    if column not in frame or group_column not in frame:
        raise ValueError(f"input must contain {group_column} and {column}")
    dates = pd.to_datetime(frame[column], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"{column} must contain valid observation dates")
    if frame[group_column].isna().any():
        raise ValueError(f"{group_column} must be present")
    positions: dict[Any, np.ndarray] = {}
    for key, pos in frame.groupby(
        group_column, sort=False, dropna=False
    ).indices.items():
        pos = np.asarray(pos, dtype=int)
        group_dates = dates.iloc[pos]
        if group_dates.duplicated().any():
            raise ValueError(f"{column} must be unique within each {group_column}")
        if not group_dates.is_monotonic_increasing:
            raise ValueError(f"rows must be chronological within each {group_column}")
        positions[key] = pos
    return dates, positions


def build_macro_features(observations: pd.DataFrame) -> pd.DataFrame:
    """Compute native-row rates differences and adjacent-month CPI change.

    Input must be ordered chronologically within each series. Output retains
    row order/index and source dates; the single value column is interpreted
    according to ``series_id`` and its definition in ``FEATURE_DEFINITIONS``.
    """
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
    dates, positions = _dates(observations, "obs_date", "series_id")
    source_dates = pd.to_datetime(observations["source_obs_date"], errors="coerce")
    if source_dates.isna().any() or not source_dates.reset_index(drop=True).equals(
        dates.reset_index(drop=True)
    ):
        raise ValueError(
            "source_obs_date must equal its native obs_date; it is not an availability time"
        )
    unknown = set(observations["series_id"].astype(str)) - {"DFF", "DFII10", "CPIAUCSL"}
    if unknown:
        raise ValueError(f"unsupported macro series: {sorted(unknown)}")

    value = pd.to_numeric(observations["value"], errors="coerce")
    if (observations["value"].notna() & value.isna()).any():
        raise ValueError("non-missing macro values must be numeric")
    expected_status = value.isna().map({True: "source_missing", False: "observed"})
    if (
        not observations["value_status"]
        .astype(str)
        .reset_index(drop=True)
        .equals(expected_status.reset_index(drop=True))
    ):
        raise ValueError("value_status must match observed/source_missing value state")

    result = np.full(len(observations), np.nan, dtype=float)
    numeric_values = value.to_numpy(dtype=float, na_value=np.nan)
    for series_id, pos in positions.items():
        current = numeric_values[pos]
        previous = np.roll(current, 1)
        previous[0] = np.nan
        if str(series_id) == "CPIAUCSL":
            month_number = np.array(
                [dates.iloc[i].year * 12 + dates.iloc[i].month for i in pos]
            )
            adjacent_month = np.diff(month_number, prepend=-1) == 1
            valid = (
                adjacent_month
                & np.isfinite(current)
                & np.isfinite(previous)
                & (previous != 0)
            )
            result[pos[valid]] = current[valid] / previous[valid] - 1.0
        else:
            valid = np.isfinite(current) & np.isfinite(previous)
            result[pos[valid]] = current[valid] - previous[valid]
    return pd.DataFrame(
        {
            "dataset_id": "public.macro_indicators",
            "series_id": observations["series_id"].to_numpy(),
            "obs_date": dates.to_numpy(),
            "source": observations["source"].to_numpy(),
            "ingested_at": observations["ingested_at"].to_numpy(),
            "macro_native_change": result,
            "feature_version": "1.0.0",
            "availability_class": AVAILABILITY_CLASS,
        },
        index=observations.index,
    )


def build_cot_features(observations: pd.DataFrame) -> pd.DataFrame:
    """Compute weekly descriptive GOLD positioning change and OI share."""
    required = {
        "commodity",
        "report_date",
        "net_speculative_position",
        "open_interest",
        "source",
        "ingested_at",
    }
    missing = required.difference(observations.columns)
    if missing:
        raise ValueError(
            f"COT observations missing required columns: {sorted(missing)}"
        )
    dates, positions = _dates(observations, "report_date", "commodity")
    unknown = set(observations["commodity"].astype(str)) - {"GOLD"}
    if unknown:
        raise ValueError(f"unsupported COT commodity: {sorted(unknown)}")
    numeric = {}
    for col in ("net_speculative_position", "open_interest"):
        numeric[col] = pd.to_numeric(observations[col], errors="coerce")
        if (observations[col].notna() & numeric[col].isna()).any():
            raise ValueError(f"non-missing {col} values must be numeric")
    net = numeric["net_speculative_position"].to_numpy(dtype=float, na_value=np.nan)
    oi = numeric["open_interest"].to_numpy(dtype=float, na_value=np.nan)
    change = np.full(len(observations), np.nan, dtype=float)
    share = np.full(len(observations), np.nan, dtype=float)
    for pos in positions.values():
        previous = np.roll(net[pos], 1)
        previous[0] = np.nan
        current = net[pos]
        valid_change = np.isfinite(current) & np.isfinite(previous)
        change[pos[valid_change]] = current[valid_change] - previous[valid_change]
        valid_share = np.isfinite(current) & np.isfinite(oi[pos]) & (oi[pos] > 0)
        share[pos[valid_share]] = current[valid_share] / oi[pos[valid_share]]
    return pd.DataFrame(
        {
            "dataset_id": "public.cot_positioning",
            "commodity": observations["commodity"].to_numpy(),
            "report_date": dates.to_numpy(),
            "source": observations["source"].to_numpy(),
            "ingested_at": observations["ingested_at"].to_numpy(),
            "cot_net_position_change": change,
            "cot_net_position_share": share,
            "feature_version": "1.0.0",
            "availability_class": AVAILABILITY_CLASS,
        },
        index=observations.index,
    )
