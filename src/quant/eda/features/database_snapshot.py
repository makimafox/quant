"""Build a reproducible feature from a point-in-time database snapshot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import argparse

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from quant.data.warehouse import commit_snapshot_transaction, get_engine
from quant.eda.features.registry import build_candidate_features


FEATURE_ID = "xauusd_snapshot_realized_volatility_20"
LOOKBACK_RETURNS = 20


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def calculate_snapshot_feature(rows: pd.DataFrame) -> dict[str, Any]:
    """Calculate trailing 20-return realized volatility from 21 ordered DB rows.

    Input rows must be chronological and contain positive observed closes. This
    function does not infer a vendor's historical bar-completion or availability
    time; it only computes from rows already present in the supplied snapshot.
    """
    required = {
        "symbol",
        "trade_date",
        "close",
        "price_status",
        "ohlc_valid",
        "ingested_at",
        "source",
        "provider_symbol",
        "source_exchange",
        "source_interval",
        "source_timestamp_th",
        "provider_timestamp_raw",
    }
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"snapshot rows missing required columns: {sorted(missing)}")
    if len(rows) != LOOKBACK_RETURNS + 1:
        raise ValueError(f"expected exactly {LOOKBACK_RETURNS + 1} source rows")

    ordered = rows.sort_values("trade_date", kind="stable").reset_index(drop=True)
    dates = pd.to_datetime(ordered["trade_date"], errors="coerce")
    if (
        dates.isna().any()
        or dates.duplicated().any()
        or not dates.is_monotonic_increasing
    ):
        raise ValueError("trade_date must be unique, valid, and strictly chronological")
    if not ordered["price_status"].eq("observed").all():
        raise ValueError("all source closes must have observed price status")
    if not ordered["ohlc_valid"].astype(bool).all():
        raise ValueError("all source rows must pass the stored OHLC validity flag")
    close = pd.to_numeric(ordered["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("all source closes must be finite and positive")
    if ordered["ingested_at"].isna().any():
        raise ValueError("source ingestion timestamps are required")
    source_identity = [
        "symbol",
        "source",
        "provider_symbol",
        "source_exchange",
        "source_interval",
    ]
    if any(ordered[column].nunique(dropna=False) != 1 for column in source_identity):
        raise ValueError("source identity, instrument, and interval must be consistent")
    if not ordered["symbol"].eq("XAUUSD").all():
        raise ValueError("snapshot feature is defined for XAUUSD source rows only")

    value = float(
        build_candidate_features(
            pd.DataFrame({"close": close}, index=pd.RangeIndex(len(close)))
        )["realized_volatility_20"].iloc[-1]
    )
    dependencies = []
    for row, close_value in zip(ordered.to_dict(orient="records"), close, strict=True):
        dependencies.append(
            {
                "symbol": str(row["symbol"]),
                "trade_date": pd.Timestamp(row["trade_date"]).date().isoformat(),
                "close": float(close_value),
                "close_float_hex": float(close_value).hex(),
                "price_status": str(row["price_status"]),
                "ohlc_valid": bool(row["ohlc_valid"]),
                "source": str(row["source"]),
                "provider_symbol": str(row["provider_symbol"]),
                "source_exchange": str(row["source_exchange"]),
                "source_interval": str(row["source_interval"]),
                "source_timestamp_th": str(row["source_timestamp_th"]),
                "provider_timestamp_raw": str(row["provider_timestamp_raw"]),
                "ingested_at": str(row["ingested_at"]),
            }
        )
    return {
        "feature_id": FEATURE_ID,
        "formula": "sqrt(sum((ln(close_i / close_(i-1)))^2 for the 20 adjacent returns ending at the latest snapshot row))",
        "units": "log-return scale",
        "lookback_returns": LOOKBACK_RETURNS,
        "first_dependency_date": dependencies[0]["trade_date"],
        "last_dependency_date": dependencies[-1]["trade_date"],
        "feature_value": value,
        "dependencies": dependencies,
        "dependency_sha256": _canonical_hash(dependencies),
        "timing_scope": "Computed only from rows visible in the recorded read-only database snapshot. No historical row-level PIT claim is made.",
    }


def build_live_snapshot_feature(
    symbol: str = "XAUUSD", engine: Engine | None = None
) -> dict[str, Any]:
    """Read the latest 21 eligible market rows in a repeatable, read-only transaction."""
    if symbol != "XAUUSD":
        raise ValueError("this registered snapshot feature is defined for XAUUSD")
    db_engine = engine or get_engine()
    with db_engine.connect() as connection:
        connection.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        metadata = (
            connection.execute(
                text(
                    "SELECT current_database() AS database_name, current_user AS database_role, "
                    "current_setting('transaction_read_only') AS transaction_read_only, "
                    "txid_current_snapshot()::text AS snapshot_id, transaction_timestamp() AS snapshot_started_at, "
                    "inet_server_addr()::text AS server_address, inet_server_port() AS server_port"
                )
            )
            .mappings()
            .one()
        )
        if metadata["transaction_read_only"] != "on":
            raise RuntimeError("database transaction is not read-only")
        rows = pd.read_sql(
            text(
                "SELECT symbol, trade_date, close, price_status, ohlc_valid, ingested_at, source, "
                "provider_symbol, source_exchange, source_interval, source_timestamp_th, "
                "provider_timestamp_raw FROM public.market_prices "
                "WHERE symbol = :symbol ORDER BY trade_date DESC LIMIT :row_count"
            ),
            connection,
            params={"symbol": symbol, "row_count": LOOKBACK_RETURNS + 1},
        )
        rows = rows.sort_values("trade_date", kind="stable").reset_index(drop=True)
        result = calculate_snapshot_feature(rows)
        available_at = connection.execute(text("SELECT clock_timestamp()")).scalar_one()
        commit_snapshot_transaction(connection)

    feature_available_at = pd.Timestamp(available_at)
    ingested = pd.to_datetime(
        [item["ingested_at"] for item in result["dependencies"]],
        utc=True,
        errors="coerce",
    )
    if (
        ingested.isna().any()
        or (ingested > feature_available_at.tz_convert("UTC")).any()
    ):
        raise ValueError(
            "all dependencies must have valid ingestion times no later than computation"
        )
    result.update(
        {
            "symbol": symbol,
            "source_table": "public.market_prices",
            "source_columns": [
                "symbol",
                "trade_date",
                "close",
                "price_status",
                "ohlc_valid",
                "ingested_at",
                "source",
                "provider_symbol",
                "source_exchange",
                "source_interval",
                "source_timestamp_th",
                "provider_timestamp_raw",
            ],
            "database": str(metadata["database_name"]),
            "database_role": str(metadata["database_role"]),
            "database_server_address": str(metadata["server_address"]),
            "database_server_port": int(metadata["server_port"]),
            "transaction_read_only": metadata["transaction_read_only"] == "on",
            "database_snapshot_id": str(metadata["snapshot_id"]),
            "snapshot_started_at": pd.Timestamp(
                metadata["snapshot_started_at"]
            ).isoformat(),
            "computed_at": feature_available_at.isoformat(),
            "feature_available_at": feature_available_at.isoformat(),
            "decision_time": feature_available_at.isoformat(),
            "implementation_path": "src/quant/eda/features/database_snapshot.py",
            "implementation_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            "transform_path": "src/quant/eda/features/registry.py",
            "transform_sha256": hashlib.sha256(
                Path(__file__).with_name("registry.py").read_bytes()
            ).hexdigest(),
            "ingestion_time_check": "all 21 dependency ingested_at values parse and precede feature_available_at",
            "research_status": "ENGINEERED_FEATURE; snapshot-scoped; not statistically or model validated",
        }
    )
    return result


def write_live_snapshot_feature(
    path: str, symbol: str = "XAUUSD", engine: Engine | None = None
) -> dict[str, Any]:
    """Write the DB-backed feature and complete input lineage as deterministic JSON."""
    result = build_live_snapshot_feature(symbol=symbol, engine=engine)
    from pathlib import Path

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build one read-only XAUUSD DB snapshot feature"
    )
    parser.add_argument(
        "output", help="JSON artifact path for value and source lineage"
    )
    parser.add_argument("--symbol", default="XAUUSD", choices=("XAUUSD",))
    args = parser.parse_args()
    artifact = write_live_snapshot_feature(args.output, symbol=args.symbol)
    print(
        json.dumps(
            {
                key: artifact[key]
                for key in (
                    "feature_id",
                    "feature_value",
                    "last_dependency_date",
                    "database_snapshot_id",
                    "computed_at",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
