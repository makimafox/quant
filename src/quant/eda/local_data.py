"""Load, normalize, and audit a local market-series CSV for EDA."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from quant.eda.feature_engineering import SOURCE_AUDIT_COLUMNS

if TYPE_CHECKING:
    from quant.eda.pipeline import EDAConfig


def load_series_impl(
    config: EDAConfig,
    *,
    ingestion_timing_audit: Any,
    observed_source_metadata: Any,
    timestamp_label_profile: Any,
    safe_float: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(config.input_path)
    needed = [config.date_column, config.value_column]
    if config.asset_column:
        needed.append(config.asset_column)
    absent = [column for column in needed if column not in raw.columns]
    if absent:
        raise ValueError(f"Missing required input columns: {', '.join(absent)}")
    if config.asset_column and config.asset is not None:
        raw = raw.loc[raw[config.asset_column].astype(str).eq(config.asset)].copy()
        if raw.empty:
            raise ValueError(
                f"No rows found for {config.asset_column}={config.asset!r}"
            )
    original_dates = pd.to_datetime(raw[config.date_column], errors="coerce", utc=True)
    invalid_dates = int(original_dates.isna().sum())
    if invalid_dates:
        raise ValueError(f"Input contains {invalid_dates} invalid timestamps")
    values = pd.to_numeric(raw[config.value_column], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Input values must be present and finite")
    order_violations = int((original_dates.diff().dropna() < pd.Timedelta(0)).sum())
    frame = pd.DataFrame({"timestamp": original_dates, "close": values.to_numpy()})
    for source_column, audit_column in SOURCE_AUDIT_COLUMNS.items():
        if source_column in raw.columns:
            frame[audit_column] = raw[source_column].astype("string").to_numpy()
    if frame["timestamp"].duplicated().any():
        duplicates = int(frame["timestamp"].duplicated(keep=False).sum())
        raise ValueError(f"Input contains duplicate timestamps ({duplicates} rows)")
    if (frame["close"] <= 0).any():
        raise ValueError("Close values must be positive to calculate log returns")
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    gaps = frame["timestamp"].diff().dropna().dt.total_seconds() / 3600
    quality_ohlc: dict[str, Any] = {
        "ohlc_columns_available": all(
            c in raw.columns for c in ("open", "high", "low", "close")
        ),
        "invalid_ohlc_rows": None,
        "negative_volume_rows": None,
        "zero_volume_rows": None,
    }
    if quality_ohlc["ohlc_columns_available"]:
        ohlc = raw[["open", "high", "low", "close"]].apply(
            pd.to_numeric, errors="coerce"
        )
        invalid = (
            ohlc.isna().any(axis=1)
            | (ohlc["high"] < ohlc[["open", "close"]].max(axis=1))
            | (ohlc["low"] > ohlc[["open", "close"]].min(axis=1))
            | (ohlc["high"] < ohlc["low"])
        ).sum()
        quality_ohlc["invalid_ohlc_rows"] = int(invalid)
    if "volume" in raw.columns:
        volume = pd.to_numeric(raw["volume"], errors="coerce")
        quality_ohlc["negative_volume_rows"] = int(volume.lt(0).sum())
        quality_ohlc["zero_volume_rows"] = int(volume.eq(0).sum())
    quality: dict[str, Any] = {
        "rows": int(len(frame)),
        "duplicate_timestamps": 0,
        "out_of_order_transitions": order_violations,
        "invalid_timestamps": invalid_dates,
        "missing_values": 0,
        "date_min": frame["timestamp"].min().isoformat(),
        "date_max": frame["timestamp"].max().isoformat(),
        "timezone_normalization": "timestamps parsed as UTC; date-only labels remain midnight UTC labels",
        "source_fields": [str(c) for c in raw.columns],
        "missing_by_column": {
            str(column): int(count) for column, count in raw.isna().sum().items()
        },
        "source_identifiers": sorted(
            raw["source"].dropna().astype(str).unique().tolist()
        )
        if "source" in raw.columns
        else [],
        "observed_provider_metadata": observed_source_metadata(raw),
        "timestamp_label_profile": timestamp_label_profile(raw, config.date_column),
        "ingestion_timing_audit": ingestion_timing_audit(raw),
        "market_field_checks": quality_ohlc,
        "median_observation_interval_hours": safe_float(gaps.median())
        if len(gaps)
        else None,
        "long_intervals_over_three_times_median": int((gaps > 3 * gaps.median()).sum())
        if len(gaps) and gaps.median() > 0
        else 0,
        "calendar_note": "Long intervals are flagged descriptively; exchange/venue calendars are not inferred.",
    }
    return frame, quality
