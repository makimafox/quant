"""Observed source timestamp and provider-label diagnostics for EDA inputs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd


def _ingestion_timing_audit(
    raw: pd.DataFrame, *, safe_float: Callable[[Any], float | None]
) -> dict[str, Any]:
    """Compare source timestamp and ingestion timestamp without inferring bar finalization."""
    source_column = next(
        (
            name
            for name in ("source_timestamp_th", "source_timestamp", "timestamp_utc")
            if name in raw.columns
        ),
        None,
    )
    if source_column is None or "ingested_at" not in raw.columns:
        return {
            "status": "unavailable",
            "reason": "source timestamp and ingested_at columns are not both available",
        }
    source_time = pd.to_datetime(raw[source_column], errors="coerce", utc=True)
    ingested_at = pd.to_datetime(raw["ingested_at"], errors="coerce", utc=True)
    valid = source_time.notna() & ingested_at.notna()
    if not valid.any():
        return {
            "status": "unavailable",
            "source_timestamp_column": source_column,
            "reason": "no valid source/ingestion timestamp pairs",
        }
    delay_hours = (
        ingested_at.loc[valid] - source_time.loc[valid]
    ).dt.total_seconds() / 3600
    unique_ingestion_times = int(ingested_at.loc[valid].nunique())
    return {
        "status": "completed",
        "source_timestamp_column": source_column,
        "ingested_at_column": "ingested_at",
        "paired_rows": int(valid.sum()),
        "invalid_timestamp_pairs": int((~valid).sum()),
        "unique_ingestion_timestamps": unique_ingestion_times,
        "ingestion_mode": "single_snapshot_timestamp"
        if unique_ingestion_times == 1
        else "multiple_ingestion_timestamps",
        "source_timestamp_after_ingestion_rows": int(delay_hours.lt(0).sum()),
        "median_source_timestamp_age_at_ingestion_hours": safe_float(
            delay_hours.median()
        ),
        "p95_source_timestamp_age_at_ingestion_hours": safe_float(
            delay_hours.quantile(0.95)
        ),
        "interpretation": "Timestamp difference only. A single shared ingestion timestamp measures snapshot age, not feed latency; source field semantics, bar completion, and point-in-time availability are not authenticated.",
    }


def _observed_source_metadata(
    raw: pd.DataFrame, *, runtime_environment: Callable[[], dict[str, Any]]
) -> dict[str, Any]:
    """Summarize provider labels as observed; do not interpret their semantics."""
    fields = (
        "provider_symbol",
        "source_exchange",
        "source_interval",
        "provider_timestamp_raw",
    )
    summary: dict[str, Any] = {}
    for field in fields:
        if field not in raw.columns:
            continue
        values = raw[field].fillna("").astype(str).str.strip()
        present = values.ne("") & values.ne("not_supplied")
        unique = sorted(values.loc[present].unique().tolist())
        summary[field] = {
            "present_rows": int(present.sum()),
            "missing_rows": int((~present).sum()),
            "unique_values": unique[:100],
            "unique_value_count": len(unique),
            "values_truncated": len(unique) > 100,
        }
    source_values = (
        set(raw["source"].dropna().astype(str).str.lower())
        if "source" in raw
        else set()
    )
    field_provenance: dict[str, Any] = {}
    if "tradingview" in source_values:
        tv_version = runtime_environment()["packages"].get("tvDatafeed")
        field_provenance = {
            "provider_symbol": {
                "status": "client_echo_of_requested_symbol",
                "origin": "TradingViewSource copies the tvDatafeed DataFrame symbol field; the installed client version constructs that field from its formatted request symbol.",
                "client": "tvDatafeed",
                "runtime_client_version": tv_version,
                "record_generation_client_version": None,
                "version_interpretation": "runtime_client_version describes this EDA environment only; the source file's generation version is unknown",
                "limitation": "This is not an independent provider attestation of the instrument.",
            },
            "source_exchange": {
                "status": "requested_value",
                "origin": "TradingViewSource.fetch_raw exchange argument",
                "limitation": "The request label does not authenticate the returned feed or venue.",
            },
            "source_interval": {
                "status": "requested_value",
                "origin": "TradingViewSource.fetch_raw interval argument",
                "limitation": "The request label does not authenticate the returned bar convention.",
            },
            "provider_timestamp_raw": {
                "status": "decoded_provider_timestamp_value",
                "origin": "Stringified from the tvDatafeed DataFrame timestamp before project timezone normalization; tvDatafeed decodes response Unix seconds to a local datetime.",
                "client": "tvDatafeed",
                "runtime_client_version": tv_version,
                "record_generation_client_version": None,
                "version_interpretation": "runtime_client_version describes this EDA environment only; the source file's generation version is unknown",
                "event_semantics": "unknown",
                "limitation": "It does not establish bar open, close, completion, publication, or availability time.",
            },
        }
    return {
        "status": "observed_labels_only" if summary else "not_supplied",
        "fields": summary,
        "field_provenance": field_provenance,
        "interpretation": "Provider metadata is preserved as supplied. Timestamp, symbol, exchange and interval semantics are not independently authenticated. Runtime client versions describe the current EDA environment, not necessarily source file generation.",
    }


def _timestamp_label_profile(raw: pd.DataFrame, date_column: str) -> dict[str, Any]:
    """Report timestamp values against date labels without assigning bar semantics."""
    timestamp_column = next(
        (
            column
            for column in (
                "source_timestamp_th",
                "timestamp_utc",
                "provider_timestamp_raw",
            )
            if column in raw.columns
        ),
        None,
    )
    if timestamp_column is None:
        return {
            "status": "NOT_SUPPLIED",
            "timestamp_column": None,
            "interpretation": "No source timestamp field is present; no timestamp semantics are inferred.",
        }
    hour_counts: dict[str, int] = {}
    date_relation = {"before_label": 0, "same_utc_date": 0, "after_label": 0}
    invalid_rows = naive_rows = 0
    for label, value in zip(raw[date_column], raw[timestamp_column]):
        try:
            label_date = pd.Timestamp(label).date()
            timestamp = pd.Timestamp(value)
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                naive_rows += 1
                continue
            utc_timestamp = timestamp.tz_convert("UTC")
        except (TypeError, ValueError, OverflowError):
            invalid_rows += 1
            continue
        hour = str(utc_timestamp.hour)
        hour_counts[hour] = hour_counts.get(hour, 0) + 1
        relation = (
            (utc_timestamp.date() < label_date, "before_label"),
            (utc_timestamp.date() == label_date, "same_utc_date"),
            (utc_timestamp.date() > label_date, "after_label"),
        )
        for matches, name in relation:
            if matches:
                date_relation[name] += 1
                break
    valid_rows = sum(hour_counts.values())
    return {
        "status": "OBSERVED_VALUES_ONLY"
        if valid_rows
        else "UNVERIFIED_TIMESTAMP_VALUES",
        "timestamp_column": timestamp_column,
        "date_label_column": date_column,
        "valid_timezone_aware_pairs": valid_rows,
        "naive_timestamp_rows": naive_rows,
        "invalid_pairs": invalid_rows,
        "source_timestamp_utc_hour_counts": hour_counts,
        "source_timestamp_utc_date_vs_label": date_relation,
        "interpretation": "Descriptive comparison of supplied values only. UTC conversion standardizes represented offsets; it does not establish whether the field marks bar open, close, session date, publication, or availability.",
    }
