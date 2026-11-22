"""Deterministic, read-only inventory of local quant data assets.

Provider labels and date fields are observations from files, not authentication
of source identity, bar completion, publication time, or point-in-time status.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


SCHEMA_VERSION = "1.0.0"
UNKNOWN = "UNKNOWN"
_DATA_EXTENSIONS = {
    ".csv",
    ".parquet",
    ".feather",
    ".arrow",
    ".jsonl",
    ".sqlite",
    ".db",
    ".xlsx",
    ".xls",
    ".pkl",
    ".pickle",
    ".npy",
    ".npz",
}
_PROVIDER = {
    "XAUUSD": ("tradingview", "XAUUSD", "OHLCV", "daily"),
    "XAGUSD": ("tradingview", "XAGUSD", "OHLCV", "daily"),
    "GSPC": ("yfinance", "^GSPC", "OHLCV", "daily"),
    "VIX": ("yfinance", "^VIX", "OHLCV", "daily"),
    "DX-Y_NYB": ("yfinance", "DX-Y.NYB", "OHLCV", "daily"),
    "DFII10": ("fred", "DFII10", "observation", "daily"),
    "DFF": ("fred", "DFF", "observation", "daily"),
    "CPIAUCSL": ("fred", "CPIAUCSL", "observation", "monthly"),
    "GOLD_COT": ("cftc", "GOLD_COT", "observation", "weekly"),
}
_UNITS = {
    "open": "price (provider units; unverified)",
    "high": "price (provider units; unverified)",
    "low": "price (provider units; unverified)",
    "close": "price (provider units; unverified)",
    "adj_close": "price (provider units; unverified)",
    "volume": "provider volume (semantics unknown)",
    "value": "series-specific; see symbol",
    "trade_date": "calendar date label",
    "obs_date": "observation/reference date, not release date",
    "report_date": "COT report reference date",
}


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_frame(path: Path) -> pd.DataFrame | None:
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        if path.suffix.lower() == ".parquet":
            return pd.read_parquet(path)
        if path.suffix.lower() in {".jsonl", ".ndjson"}:
            return pd.read_json(path, lines=True)
    except (OSError, ValueError, ImportError, UnicodeError):
        return None
    return None


def _key_columns(columns: list[str]) -> list[str]:
    for key in (
        ("symbol", "date"),
        ("symbol", "trade_date"),
        ("series_id", "obs_date"),
        ("commodity", "report_date"),
        ("trade_date",),
        ("date",),
        ("obs_date",),
        ("report_date",),
    ):
        if set(key) <= set(columns):
            return list(key)
    return []


def _quality(frame: pd.DataFrame | None) -> dict[str, Any]:
    if frame is None:
        return {
            "rows": None,
            "columns": [],
            "null_cells": None,
            "missing_by_column": {},
            "duplicate_key_columns": [],
            "duplicate_key_rows": None,
            "duplicate_rows": None,
            "coverage": {},
            "quality_stats": {},
        }
    cols = [str(c) for c in frame.columns]
    keys = _key_columns(cols)
    date_candidates = [
        c
        for c in ("trade_date", "date", "obs_date", "report_date", "timestamp_utc")
        if c in cols
    ]
    coverage = {}
    for col in date_candidates:
        values = pd.to_datetime(frame[col], errors="coerce", utc=True).dropna()
        coverage[col] = {
            "minimum": values.min().isoformat() if len(values) else None,
            "maximum": values.max().isoformat() if len(values) else None,
            "semantics": _date_semantics(col),
        }
    duplicates = int(frame.duplicated(keys, keep=False).sum()) if keys else None
    stats: dict[str, Any] = {}
    if {"open", "high", "low", "close"} <= set(cols):
        vals = frame[["open", "high", "low", "close"]].apply(
            pd.to_numeric, errors="coerce"
        )
        stats["ohlc_nonpositive_rows"] = int((vals <= 0).any(axis=1).sum())
        stats["ohlc_incoherent_rows"] = int(
            (
                (vals.high < vals[["open", "close", "low"]].max(axis=1))
                | (vals.low > vals[["open", "close", "high"]].min(axis=1))
            ).sum()
        )
    return {
        "rows": int(len(frame)),
        "columns": cols,
        "null_cells": int(frame.isna().sum().sum()),
        "missing_by_column": {
            str(k): int(v) for k, v in frame.isna().sum().items() if v
        },
        "duplicate_key_columns": keys,
        "duplicate_key_rows": duplicates,
        "duplicate_rows": int(frame.duplicated(keep=False).sum()),
        "coverage": coverage,
        "quality_stats": stats,
    }


def _date_semantics(column: str) -> str:
    return {
        "timestamp_utc": "UTC timestamp label; bar event/completion meaning unverified",
        "timestamp": "raw timestamp; timezone/bar meaning unverified",
        "trade_date": "cleaned source date/session label; not a known-at time",
        "obs_date": "economic observation/reference date, not publication time",
        "report_date": "COT report reference date, not publication time",
        "date": "source date; semantics depend on provider/instrument",
    }.get(column, UNKNOWN)


def _source_metadata(
    path: Path, columns: list[str], frame: pd.DataFrame | None
) -> dict[str, Any]:
    stem = path.stem.removesuffix("_raw")
    meta = _PROVIDER.get(stem)
    if path.name == "cleaned_market_prices.csv":
        provider, instrument, data_type, frequency = (
            "mixed: tradingview+yfinance",
            "five symbols",
            "OHLCV",
            "daily",
        )
    elif path.name == "cleaned_macro_indicators.csv":
        provider, instrument, data_type, frequency = (
            "fred",
            "DFII10; DFF; CPIAUCSL",
            "observation",
            "daily+monthly",
        )
    elif path.name == "cleaned_cot_positioning.csv":
        provider, instrument, data_type, frequency = (
            "cftc",
            "GOLD_COT",
            "observation",
            "weekly",
        )
    elif meta:
        provider, instrument, data_type, frequency = meta
    else:
        provider, instrument, data_type, frequency = (
            UNKNOWN,
            UNKNOWN,
            "observation" if "value" in columns else UNKNOWN,
            UNKNOWN,
        )
    if frame is not None:
        if "source" in frame.columns:
            observed = sorted(str(x) for x in frame["source"].dropna().unique())
            if observed:
                provider = ";".join(observed)
        instrument_col = next(
            (
                name
                for name in ("provider_symbol", "symbol", "series_id", "commodity")
                if name in frame.columns
            ),
            None,
        )
        if instrument_col:
            observed_instruments = sorted(
                str(x) for x in frame[instrument_col].dropna().unique()
            )
            if observed_instruments:
                instrument = ";".join(observed_instruments)
    date_fields = [
        c
        for c in (
            "timestamp",
            "timestamp_utc",
            "trade_date",
            "date",
            "obs_date",
            "report_date",
        )
        if c in columns
    ]
    labels = {c: _date_semantics(c) for c in date_fields}
    if "ingested_at" in columns:
        labels["ingested_at"] = (
            "local fetch/ingestion time; not source availability time"
        )
    if "provider_timestamp_raw" in columns:
        labels["provider_timestamp_raw"] = (
            "provider timestamp string; bar/session semantics unverified"
        )
    return {
        "provider_source_labels": [provider]
        if ";" not in provider
        else provider.split(";"),
        "provider": provider,
        "instrument_or_series": instrument,
        "data_type": data_type,
        "frequency": frequency,
        "timestamp_date_fields": labels,
        "units_by_column": {c: _UNITS.get(c, UNKNOWN) for c in columns},
    }


def _primary_record(path: Path, root: Path, kind: str) -> dict[str, Any]:
    frame = _read_frame(path)
    quality = _quality(frame)
    columns = quality["columns"]
    meta = _source_metadata(path, columns, frame)
    relpath = _relative(path, root)
    raw_or_cleaned = "raw" if "/raw/" in f"/{relpath}" else "cleaned"
    if "/quality/" in f"/{relpath}":
        source_class = "quality_sidecar"
    elif path.name == "quant_daily_features.csv":
        source_class = "derived_features"
    else:
        source_class = raw_or_cleaned
    is_source = source_class in {"raw", "cleaned"}
    eligibility = (
        "eligible_under_explicit_exploratory_assumption"
        if is_source and meta["provider"] != UNKNOWN
        else "descriptive_only"
        if is_source
        else "present_but_excluded"
    )
    if path.name == "quant_daily_features.csv":
        eligibility = "present_but_excluded_from_PIT; exploratory_only"
    record_class = (
        "primary_source"
        if is_source
        else "derived_observation_table"
        if source_class == "derived_features"
        else "quality_sidecar"
    )
    return {
        "path": _relative(path, root),
        "format": path.suffix.lower().lstrip("."),
        "record_class": record_class,
        "raw_cleaned_class": source_class,
        **meta,
        **quality,
        "revision_status": "UNKNOWN; revision/vintage history not contained in this file",
        "session_semantics": "UNKNOWN; source label is not authenticated session/close time",
        "update_cadence": "UNKNOWN from local snapshot",
        "exploratory_eligibility": eligibility,
        "provenance_caveats": [
            "Provider labels are file metadata, not independent authentication.",
            "Observed ingestion time does not establish historical availability.",
        ],
        "license_caveat": "UNKNOWN; local files do not establish provider terms or redistribution rights.",
        "byte_size": path.stat().st_size,
        "sha256": _sha256(path),
    }


def build_project_data_inventory(repo_root: str | Path) -> dict[str, Any]:
    """Discover local datasets and report artifacts without changing the tree."""
    root = Path(repo_root).resolve()
    source_root = root / "src" / "quant" / "data"
    primary: list[dict[str, Any]] = []
    non_source: list[dict[str, Any]] = []
    if source_root.exists():
        for path in sorted(
            p
            for p in source_root.rglob("*")
            if p.is_file() and p.suffix.lower() in _DATA_EXTENSIONS
        ):
            record = _primary_record(path, root, "source")
            (
                primary if record["record_class"] == "primary_source" else non_source
            ).append(record)
    derived_names = {
        "Gold_Native_Sessions_And_Returns.csv",
        "Native_Daily_Changes_Panel.csv",
        "Wide_Source_Changes_Panel.csv",
        "Daily_Pair_Alignment_Audit.csv",
        "Native_Event_Clock_Audit.csv",
        "COT_Native_Weekly_Pairs.csv",
        "CPI_Native_Monthly_Pairs.csv",
        "Independent_Event_Assignments.csv",
        "Timestamp_Session_Audit.csv",
    }
    derived = []
    eda_root = root / "EDA"
    if eda_root.exists():
        for path in sorted(
            p for p in eda_root.rglob("*.csv") if p.name in derived_names
        ):
            quality = _quality(_read_frame(path))
            derived.append(
                {
                    "path": _relative(path, root),
                    "format": "csv",
                    "record_class": "derived_observation_table",
                    **quality,
                    "source_status": "derived_from_local_sources; not an independent feed",
                    "exploratory_eligibility": "descriptive_only_or_assumption_bound",
                }
            )
    all_files = [
        p
        for p in root.rglob("*")
        if p.is_file() and ".git" not in p.parts and ".venv" not in p.parts
    ]
    dataset_files = [p for p in all_files if p.suffix.lower() in _DATA_EXTENSIONS]
    report_root = root / "reports" / "figures"
    reports = [p for p in dataset_files if report_root in p.parents]
    report_counts: dict[str, int] = {}
    report_hashes: set[str] = set()
    for path in reports:
        report_counts[path.suffix.lower().lstrip(".")] = (
            report_counts.get(path.suffix.lower().lstrip("."), 0) + 1
        )
        report_hashes.add(_sha256(path))
    caches = []
    dbs = []
    for path in all_files:
        relparts = path.relative_to(root).parts
        if any(
            part in {"__pycache__", ".ipython", ".mplconfig", ".cache"}
            for part in relparts
        ):
            caches.append(_relative(path, root))
        if path.suffix.lower() in {".sqlite", ".db"}:
            dbs.append(_relative(path, root))
    code_candidates = [
        "src/quant/data/pipeline/raw_ingestion.py",
        "src/quant/data/sources/tradingview_fetch.py",
        "src/quant/data/sources/yfinance_fetch.py",
        "src/quant/data/sources/fred_fetch.py",
        "src/quant/data/sources/cftc_fetch.py",
    ]
    return json.loads(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "primary_source_datasets": primary,
                "non_source_data_artifacts": non_source,
                "derived_observation_level_eda_tables": derived,
                "discovery": {
                    "primary_data_root_present": source_root.exists(),
                    "additional_project_dataset_file_count": len(dataset_files),
                    "reports_figures": {
                        "file_count": len(reports),
                        "counts_by_format": dict(sorted(report_counts.items())),
                        "unique_content_hash_count": len(report_hashes),
                        "classification": "generated research artifacts; not independent source feeds",
                    },
                    "cache_files": sorted(caches),
                    "database_files": sorted(dbs),
                    "ingestion_locations": [
                        p for p in code_candidates if (root / p).is_file()
                    ],
                },
            },
            sort_keys=True,
        )
    )
