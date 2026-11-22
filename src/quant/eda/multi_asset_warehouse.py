"""Read-only PostgreSQL snapshots for the Phase 24 daily-label baseline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sqlalchemy import bindparam, text
from sqlalchemy.engine import Engine

from quant.data.warehouse import get_engine
from quant.eda.multi_asset_identity import (
    KNOWN_MARKET_SYMBOLS,
    REQUEST_ECHO_PREFIX,
    UNVERIFIED_PROVIDER_SYMBOL,
    FeedObservationContract,
    identity_from_observed_labels,
    validate_observations,
)


SYMBOLS = tuple(KNOWN_MARKET_SYMBOLS)
MARKET_SQL = """SELECT trade_date,symbol,open,high,low,close,ohlc_valid,source,
provider_symbol,source_interval,source_timestamp_th,ingested_at
FROM market_prices WHERE symbol IN :symbols ORDER BY symbol,trade_date"""
SNAPSHOT_START_SQL = "SELECT current_database() database_name, current_setting('transaction_isolation') isolation, current_setting('transaction_read_only') read_only, txid_current_snapshot()::text snapshot_id, transaction_timestamp() started_at"
SNAPSHOT_END_SQL = "SELECT current_setting('transaction_isolation') isolation, current_setting('transaction_read_only') read_only, txid_current_snapshot()::text snapshot_id"


class MultiAssetWarehouseError(ValueError):
    """The current source snapshot cannot safely define the configured feeds."""


@dataclass(frozen=True)
class MultiAssetSnapshot:
    """In-memory observations and aggregate diagnostics; rows are never persisted."""

    rows_by_symbol: dict[str, pd.DataFrame]
    contracts: dict[str, FeedObservationContract]
    quality_by_symbol: dict[str, dict[str, Any]]
    metadata: dict[str, Any]


def _canonical_rows(rows: pd.DataFrame) -> bytes:
    frame = rows.sort_values(["trade_date", "symbol"], kind="mergesort").copy()
    frame["trade_date"] = pd.to_datetime(frame.trade_date, utc=True).dt.strftime(
        "%Y-%m-%d"
    )
    for col in ("open", "high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="raise").astype("float64")
    return frame.to_csv(
        index=False, lineterminator="\n", float_format="%.17g", na_rep="<NULL>"
    ).encode()


def _label(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text_value = str(value).strip()
    return text_value if text_value else None


def _collapse_feed_label(
    values: pd.Series, *, unverified: bool, field: str, symbol: str
) -> str:
    """Collapse legacy missing labels and at most one explicit request echo."""
    labels = {_label(value) for value in values}
    if not unverified:
        if len(labels) != 1:
            raise MultiAssetWarehouseError(f"conflicting {field} labels for {symbol}")
        return next(iter(labels)) or "not_supplied"
    missing = {None, "", "not_supplied", "not supplied", "unknown", "none", "null"}
    echoes = {
        label
        for label in labels
        if isinstance(label, str) and label.startswith(REQUEST_ECHO_PREFIX)
    }
    unexpected = labels.difference(missing | echoes)
    if unexpected:
        raise MultiAssetWarehouseError(
            f"unexpected {field} identity label for {symbol}; only REQUEST_ECHO values are allowed"
        )
    if len(echoes) > 1:
        raise MultiAssetWarehouseError(
            f"conflicting {field} request echoes for {symbol}"
        )
    return next(iter(echoes)) if echoes else "not_supplied"


def validate_snapshot(
    rows: pd.DataFrame,
    *,
    snapshot_id: str,
    read_started_at_utc: str,
    read_finished_at_utc: str,
    expected_symbols: Sequence[str] = SYMBOLS,
) -> MultiAssetSnapshot:
    required = {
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
    }
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise MultiAssetWarehouseError(
            f"PostgreSQL market snapshot lacks columns: {missing}"
        )
    if rows.empty:
        raise MultiAssetWarehouseError(
            "no configured market observations were returned"
        )
    output = {}
    contracts = {}
    quality = {}
    series_hashes = {}
    selected = tuple(expected_symbols)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(s not in SYMBOLS for s in selected)
    ):
        raise MultiAssetWarehouseError(
            "requested symbols must be a nonempty unique subset of the five registered feeds"
        )
    unexpected = set(rows.symbol.astype(str)) - set(selected)
    if unexpected:
        raise MultiAssetWarehouseError(
            f"query returned unrequested symbols: {sorted(unexpected)}"
        )
    for symbol in selected:
        part = rows.loc[rows.symbol.astype(str).eq(symbol)].copy()
        if part.empty:
            quality[symbol] = {
                "status": "PENDING_DATA",
                "row_count": 0,
                "reason": "symbol has no observations",
            }
            continue
        part = part.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
        spec = KNOWN_MARKET_SYMBOLS[symbol]
        sources = {_label(x) for x in part.source}
        if len(sources) != 1:
            raise MultiAssetWarehouseError(f"conflicting source labels for {symbol}")
        observed_source = next(iter(sources))
        provider_unverified = spec["provider_symbol"] == UNVERIFIED_PROVIDER_SYMBOL
        interval_unverified = spec["interval"] == "UNVERIFIED_INTERVAL"
        observed_provider = _collapse_feed_label(
            part.provider_symbol,
            unverified=provider_unverified,
            field="provider symbol",
            symbol=symbol,
        )
        observed_interval = _collapse_feed_label(
            part.source_interval,
            unverified=interval_unverified,
            field="source interval",
            symbol=symbol,
        )
        # Store explicit missing labels in the identity contract; never fill them
        # from the canonical ticker or infer a provider interval.
        contract = identity_from_observed_labels(
            canonical_symbol=symbol,
            source=observed_source or "",
            provider_symbol=observed_provider,
            source_interval=observed_interval,
        )
        audit = validate_observations(part, contract)
        dates = pd.to_datetime(part.trade_date, utc=True, errors="coerce")
        ingested = pd.to_datetime(part.ingested_at, utc=True, errors="coerce")
        closes = pd.to_numeric(part.close, errors="coerce").to_numpy(dtype=float)
        returns = np.diff(np.log(closes))
        event_rule = "QUARANTINED_UNRESOLVED_EVENT" if symbol == "XAGUSD" else None
        if symbol == "XAGUSD":
            audit = {
                **audit,
                "status": "QUARANTINED_ANOMALY",
                "reasons": [
                    "Phase 23 documented unresolved 2026-01-29 source outlier; preserve raw row and do not forecast until provenance is resolved"
                ],
            }
        else:
            audit = {
                **audit,
                "status": "ELIGIBLE_EXPLORATORY",
                "reasons": [
                    "source/provider/session/time availability remains unverified; native observation order is assumed"
                ],
            }
        data_hash = hashlib.sha256(_canonical_rows(part)).hexdigest()
        output[symbol] = part
        contracts[symbol] = contract
        series_hashes[symbol] = data_hash
        quality[symbol] = {
            **audit,
            "date_start": dates.min().date().isoformat(),
            "date_end": dates.max().date().isoformat(),
            "row_count": int(len(part)),
            "close_return_count": int(len(returns)),
            "close_return_missing_or_nonfinite": int((~np.isfinite(returns)).sum()),
            "minimum_log_return": float(np.min(returns)),
            "maximum_log_return": float(np.max(returns)),
            "latest_row_ingested_at_utc": ingested.iloc[-1].isoformat()
            if pd.notna(ingested.iloc[-1])
            else None,
            "latest_ingested_at_parseable": bool(pd.notna(ingested.iloc[-1])),
            "latest_observation_time_semantics": "pipeline ingestion text; not authenticated provider availability",
            "unresolved_anomaly_policy": event_rule,
            "series_input_sha256": data_hash,
            "raw_rows_persisted": False,
        }
    before_ok = bool(snapshot_id)
    return MultiAssetSnapshot(
        output,
        contracts,
        quality,
        {
            "source": "PostgreSQL market_prices only",
            "database_snapshot_id": snapshot_id,
            "transaction": "REPEATABLE READ, READ ONLY",
            "read_only_verified": before_ok,
            "snapshot_stable": before_ok,
            "read_started_at_utc": read_started_at_utc,
            "read_finished_at_utc": read_finished_at_utc,
            "source_series_sha256": series_hashes,
            "requested_symbols": sorted(selected),
            "symbols_returned": sorted(output),
            "missing_symbols": [s for s in selected if s not in output],
            "target_labels_read": False,
            "raw_rows_persisted": False,
            "source_query_sha256": hashlib.sha256(MARKET_SQL.encode()).hexdigest(),
        },
    )


def read_multi_asset_snapshot(
    *, engine: Engine | None = None, symbols: Sequence[str] = SYMBOLS
) -> MultiAssetSnapshot:
    """Read configured market rows once under a stable, read-only snapshot."""
    selected = engine or get_engine()
    wanted = tuple(symbols)
    if (
        not wanted
        or len(set(wanted)) != len(wanted)
        or any(s not in SYMBOLS for s in wanted)
    ):
        raise MultiAssetWarehouseError(
            "requested symbols must be a nonempty unique subset of the five registered feeds"
        )
    read_started = datetime.now(timezone.utc)
    with selected.connect() as conn:
        tx = conn.begin()
        try:
            conn.execute(
                text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            )
            before = conn.execute(text(SNAPSHOT_START_SQL)).mappings().one()
            if before["isolation"] != "repeatable read" or before["read_only"] != "on":
                raise MultiAssetWarehouseError(
                    "source transaction is not repeatable-read/read-only"
                )
            statement = text(MARKET_SQL).bindparams(
                bindparam("symbols", expanding=True)
            )
            rows = pd.read_sql(statement, conn, params={"symbols": list(wanted)})
            after = conn.execute(text(SNAPSHOT_END_SQL)).mappings().one()
            if (
                after["isolation"] != "repeatable read"
                or after["read_only"] != "on"
                or after["snapshot_id"] != before["snapshot_id"]
            ):
                raise MultiAssetWarehouseError(
                    "database snapshot/read-only state changed during query"
                )
            tx.commit()
        except Exception:
            tx.rollback()
            raise
    read_finished = datetime.now(timezone.utc)
    return validate_snapshot(
        rows,
        snapshot_id=str(before["snapshot_id"]),
        read_started_at_utc=read_started.isoformat(),
        read_finished_at_utc=read_finished.isoformat(),
        expected_symbols=wanted,
    )
