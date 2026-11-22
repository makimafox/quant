"""Read-only PostgreSQL snapshots for prospective XAUUSD forecasts.

This module returns market rows to its caller for in-memory forecasting. It does
not calculate labels, persist observations, or authenticate historical PIT.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from quant.data.warehouse import get_engine


XAU_COLUMNS = (
    "trade_date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "ohlc_valid",
    "source",
    "provider_symbol",
    "source_interval",
    "source_timestamp_th",
    "ingested_at",
)
XAU_QUERY = """
SELECT trade_date, symbol, open, high, low, close, ohlc_valid,
       source, provider_symbol, source_interval, source_timestamp_th, ingested_at
FROM market_prices
WHERE symbol = 'XAUUSD'
  AND (CAST(:after_date AS date) IS NULL OR trade_date > CAST(:after_date AS date))
ORDER BY trade_date ASC
"""
XAU_ROW_QUERY = """
SELECT trade_date, symbol, open, high, low, close, ohlc_valid,
       source, provider_symbol, source_interval, source_timestamp_th, ingested_at
FROM market_prices
WHERE symbol = 'XAUUSD' AND trade_date = :trade_date
ORDER BY trade_date ASC
"""


class WarehouseSnapshotError(ValueError):
    """The source snapshot cannot safely define an XAUUSD forecast origin."""


@dataclass(frozen=True)
class XauSnapshot:
    """In-memory rows plus safe provenance metadata; rows are never serialized here."""

    rows: pd.DataFrame
    metadata: dict[str, Any]


def _canonical_row_payload(frame: pd.DataFrame) -> bytes:
    canonical = frame.loc[:, XAU_COLUMNS].copy()
    canonical["trade_date"] = pd.to_datetime(
        canonical["trade_date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")
    for column in ("open", "high", "low", "close"):
        canonical[column] = pd.to_numeric(canonical[column], errors="raise").astype(
            "float64"
        )
    return canonical.to_csv(
        index=False, lineterminator="\n", float_format="%.17g"
    ).encode("utf-8")


def digest_xau_rows(frame: pd.DataFrame) -> str:
    """Return the canonical SHA-256 for validated-shape XAU rows, never row values."""
    missing = sorted(set(XAU_COLUMNS).difference(frame.columns))
    if missing:
        raise WarehouseSnapshotError(f"XAUUSD rows lack digest columns: {missing}")
    return hashlib.sha256(_canonical_row_payload(frame)).hexdigest()


def _validate_rows(
    frame: pd.DataFrame, *, after_date: Any | None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    missing = sorted(set(XAU_COLUMNS).difference(frame.columns))
    if missing:
        raise WarehouseSnapshotError(f"XAUUSD query lacks required columns: {missing}")
    rows = frame.loc[:, XAU_COLUMNS].copy()
    if rows.empty and after_date is not None:
        return rows, {
            "source": "postgresql",
            "table": "market_prices",
            "symbol": "XAUUSD",
            "source_identity_status": "OBSERVED_UNVERIFIED",
            "pit_status": "UNVERIFIED",
            "row_count": 0,
            "origin_trade_date": None,
            "max_seen_trade_date": None,
            "input_rows_sha256": hashlib.sha256(b"").hexdigest(),
            "warehouse_watermark": None,
            "duplicate_trade_date_count": 0,
            "invalid_ohlc_count": 0,
            "calendar_day_step_counts": {},
            "calendar_steps_are_not_session_gap_claims": True,
            "after_date_filter": pd.Timestamp(after_date).date().isoformat(),
        }
    rows["trade_date"] = pd.to_datetime(rows["trade_date"], errors="raise", utc=True)
    if rows.empty:
        raise WarehouseSnapshotError("no XAUUSD rows returned")
    if rows["symbol"].isna().any() or not rows["symbol"].astype(str).eq("XAUUSD").all():
        raise WarehouseSnapshotError("query returned a missing or unexpected symbol")
    if (
        rows["trade_date"].duplicated().any()
        or not rows["trade_date"].is_monotonic_increasing
    ):
        raise WarehouseSnapshotError("duplicate or nonchronological XAUUSD trade_date")
    if after_date is not None:
        after = pd.Timestamp(after_date)
        after = (
            after.tz_localize("UTC")
            if after.tzinfo is None
            else after.tz_convert("UTC")
        )
        if not rows["trade_date"].gt(after).all():
            raise WarehouseSnapshotError(
                "post-origin query returned a row at or before its origin"
            )
    for column in ("open", "high", "low", "close"):
        rows[column] = pd.to_numeric(rows[column], errors="raise")
    ohlc = rows[["open", "high", "low", "close"]].to_numpy(dtype=float)
    coherent = (rows["low"].to_numpy() <= np.minimum(rows["open"], rows["close"])) & (
        rows["high"].to_numpy() >= np.maximum(rows["open"], rows["close"])
    )
    if (
        not np.isfinite(ohlc).all()
        or (ohlc <= 0).any()
        or not coherent.all()
        or rows["ohlc_valid"].isna().any()
        or not rows["ohlc_valid"].eq(True).all()
    ):
        raise WarehouseSnapshotError(
            "XAUUSD contains invalid, nonpositive, or incoherent OHLC"
        )
    for column in (
        "source",
        "provider_symbol",
        "source_interval",
        "source_timestamp_th",
        "ingested_at",
    ):
        if rows[column].isna().any():
            raise WarehouseSnapshotError(
                f"XAUUSD provenance column {column} contains missing values"
            )
    sources = set(rows["source"].dropna().astype(str).str.lower())
    providers = set(rows["provider_symbol"].dropna().astype(str))
    intervals = set(rows["source_interval"].dropna().astype(str))
    # These are observed labels, not authenticated provider/PIT evidence.
    if (
        sources != {"tradingview"}
        or providers != {"OANDA:XAUUSD"}
        or intervals != {"1d"}
    ):
        raise WarehouseSnapshotError("observed source/provider/interval labels changed")
    date_steps = rows["trade_date"].diff().dt.days.dropna().astype(int)
    digest = hashlib.sha256(_canonical_row_payload(rows)).hexdigest()
    metadata = {
        "source": "postgresql",
        "table": "market_prices",
        "symbol": "XAUUSD",
        "observed_source_label": "tradingview",
        "observed_provider_symbol": "OANDA:XAUUSD",
        "observed_source_interval": "1d",
        "source_identity_status": "OBSERVED_UNVERIFIED",
        "pit_status": "UNVERIFIED",
        "row_count": int(len(rows)),
        "origin_trade_date": rows["trade_date"].iloc[-1].date().isoformat(),
        "first_trade_date": rows["trade_date"].iloc[0].date().isoformat(),
        "max_seen_trade_date": rows["trade_date"].iloc[-1].date().isoformat(),
        "input_rows_sha256": digest,
        "warehouse_watermark": {
            "max_trade_date": rows["trade_date"].iloc[-1].date().isoformat(),
            "max_row_sha256": hashlib.sha256(
                _canonical_row_payload(rows.iloc[[-1]])
            ).hexdigest(),
        },
        "duplicate_trade_date_count": 0,
        "invalid_ohlc_count": 0,
        "calendar_day_step_counts": {
            str(int(k)): int(v)
            for k, v in date_steps.value_counts().sort_index().items()
        },
        "calendar_steps_are_not_session_gap_claims": True,
        "after_date_filter": None
        if after_date is None
        else pd.Timestamp(after_date).date().isoformat(),
    }
    return rows, metadata


def read_xau_snapshot(
    *, engine: Engine | None = None, after_date: Any | None = None
) -> XauSnapshot:
    """Read XAUUSD rows in a PostgreSQL repeatable-read, read-only transaction.

    With no ``after_date``, returns the current warehouse snapshot so the caller
    can select its latest available origin. For delayed maturity, pass the
    committed origin to read only rows observed after it. The function does not
    compute targets or forecast values.
    """
    selected_engine = engine or get_engine()
    read_started = datetime.now(timezone.utc)
    with selected_engine.connect() as connection:
        transaction = connection.begin()
        try:
            connection.execute(
                text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            )
            params = {
                "after_date": None
                if after_date is None
                else pd.Timestamp(after_date).date()
            }
            frame = pd.read_sql(text(XAU_QUERY), connection, params=params)
            transaction.commit()
        except Exception:
            transaction.rollback()
            raise
    read_finished = datetime.now(timezone.utc)
    rows, metadata = _validate_rows(frame, after_date=after_date)
    metadata.update(
        {
            "read_started_at_utc": read_started.isoformat(),
            "read_finished_at_utc": read_finished.isoformat(),
            "database_transaction": "REPEATABLE READ, READ ONLY",
            "read_time_is_not_historical_availability_evidence": True,
            "raw_rows_persisted": False,
        }
    )
    return XauSnapshot(rows=rows, metadata=metadata)


def read_xau_row(trade_date: Any, *, engine: Engine | None = None) -> XauSnapshot:
    """Read one XAUUSD origin row to check for post-commit source revision.

    This deliberately queries only the named committed origin date; it does
    not read subsequent outcomes or calculate a label.
    """
    selected_engine = engine or get_engine()
    read_started = datetime.now(timezone.utc)
    day = pd.Timestamp(trade_date).date()
    with selected_engine.connect() as connection:
        transaction = connection.begin()
        try:
            connection.execute(
                text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            )
            frame = pd.read_sql(
                text(XAU_ROW_QUERY), connection, params={"trade_date": day}
            )
            transaction.commit()
        except Exception:
            transaction.rollback()
            raise
    read_finished = datetime.now(timezone.utc)
    rows, metadata = _validate_rows(frame, after_date=None)
    if len(rows) != 1 or rows["trade_date"].iloc[0].date() != day:
        raise WarehouseSnapshotError(
            "origin-row query did not return exactly the requested trade_date"
        )
    metadata.update(
        {
            "read_started_at_utc": read_started.isoformat(),
            "read_finished_at_utc": read_finished.isoformat(),
            "database_transaction": "REPEATABLE READ, READ ONLY",
            "read_time_is_not_historical_availability_evidence": True,
            "raw_rows_persisted": False,
            "query_scope": "single committed origin row only",
        }
    )
    return XauSnapshot(rows=rows, metadata=metadata)


def metadata_json(snapshot: XauSnapshot) -> str:
    """Serialize only safe aggregate/provenance metadata, never row values."""
    return json.dumps(snapshot.metadata, sort_keys=True, separators=(",", ":"))
