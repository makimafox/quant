"""Snapshot-scoped OHLC features with explicit source lineage.

These computations describe rows visible in a read-only database snapshot. They
do not assert that a historical daily bar was complete or available at its
labelled trade date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from quant.data.warehouse import commit_snapshot_transaction, get_engine


FEATURE_ID = "xauusd_snapshot_close_location_value"
FORMULA = "(2 * close_t - high_t - low_t) / (high_t - low_t)"


def _hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def calculate_close_location_snapshot(rows: pd.DataFrame) -> dict[str, Any]:
    """Compute current-row close location from one quality-valid OHLC row."""
    required = {
        "symbol",
        "trade_date",
        "open",
        "high",
        "low",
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
        raise ValueError(f"snapshot row missing required columns: {sorted(missing)}")
    if len(rows) != 1:
        raise ValueError("expected exactly one latest source row")

    row = rows.iloc[0]
    date = pd.to_datetime(row["trade_date"], errors="coerce")
    if pd.isna(date):
        raise ValueError("trade_date must be valid")
    if row["symbol"] != "XAUUSD":
        raise ValueError("snapshot feature is defined for XAUUSD source rows only")
    valid_flag = isinstance(row["ohlc_valid"], (bool, np.bool_)) and bool(
        row["ohlc_valid"]
    )
    if row["price_status"] != "observed" or not valid_flag:
        raise ValueError("source row must have observed status and valid OHLC")
    if pd.isna(row["ingested_at"]):
        raise ValueError("source ingestion timestamp is required")
    source_identity = (
        "source",
        "provider_symbol",
        "source_exchange",
        "source_interval",
    )
    if any(
        pd.isna(row[column]) or str(row[column]).strip() == ""
        for column in source_identity
    ):
        raise ValueError("source identity fields must be present")

    prices = {
        field: float(pd.to_numeric(pd.Series([row[field]]), errors="coerce").iloc[0])
        for field in ("open", "high", "low", "close")
    }
    if not np.isfinite(list(prices.values())).all() or any(
        value <= 0 for value in prices.values()
    ):
        raise ValueError("OHLC values must be finite and positive")
    if (
        prices["high"] < prices["low"]
        or not prices["low"] <= prices["close"] <= prices["high"]
        or not prices["low"] <= prices["open"] <= prices["high"]
    ):
        raise ValueError("OHLC range must contain open and close")
    width = prices["high"] - prices["low"]
    if width <= 0:
        raise ValueError("close location is undefined for a zero-width OHLC range")

    dependency = {
        "symbol": str(row["symbol"]),
        "trade_date": date.date().isoformat(),
        **prices,
        "ohlc_float_hex": {key: value.hex() for key, value in prices.items()},
        "price_status": str(row["price_status"]),
        "ohlc_valid": bool(row["ohlc_valid"]),
        "ingested_at": str(row["ingested_at"]),
        "source": str(row["source"]),
        "provider_symbol": str(row["provider_symbol"]),
        "source_exchange": str(row["source_exchange"]),
        "source_interval": str(row["source_interval"]),
        "source_timestamp_th": str(row["source_timestamp_th"]),
        "provider_timestamp_raw": str(row["provider_timestamp_raw"]),
    }
    value = (2 * prices["close"] - prices["high"] - prices["low"]) / width
    return {
        "feature_id": FEATURE_ID,
        "formula": FORMULA,
        "units": "bounded range position [-1, 1]",
        "feature_value": float(value),
        "dependency_date": dependency["trade_date"],
        "dependencies": [dependency],
        "dependency_sha256": _hash([dependency]),
        "timing_scope": "Latest row visible in the recorded read-only database snapshot; no historical bar-completion or point-in-time claim.",
        "research_status": "ENGINEERED_FEATURE; snapshot-scoped descriptive transform; not statistically validated or approved for prediction.",
    }


def build_live_close_location_snapshot(engine: Engine | None = None) -> dict[str, Any]:
    """Read the latest XAUUSD row and calculate its close location read-only."""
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
                "SELECT symbol, trade_date, open, high, low, close, price_status, ohlc_valid, ingested_at, "
                "source, provider_symbol, source_exchange, source_interval, source_timestamp_th, "
                "provider_timestamp_raw FROM public.market_prices WHERE symbol = :symbol "
                "ORDER BY trade_date DESC LIMIT 1"
            ),
            connection,
            params={"symbol": "XAUUSD"},
        )
        result = calculate_close_location_snapshot(rows)
        available_at = connection.execute(text("SELECT clock_timestamp()")).scalar_one()
        commit_snapshot_transaction(connection)

    available_at = pd.Timestamp(available_at)
    ingested_at = pd.to_datetime(
        result["dependencies"][0]["ingested_at"], utc=True, errors="coerce"
    )
    if pd.isna(ingested_at) or ingested_at > available_at.tz_convert("UTC"):
        raise ValueError(
            "source ingestion timestamp must be valid and no later than computation"
        )
    result.update(
        {
            "symbol": "XAUUSD",
            "source_table": "public.market_prices",
            "source_columns": [
                "symbol",
                "trade_date",
                "open",
                "high",
                "low",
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
            "transaction_read_only": True,
            "database_snapshot_id": str(metadata["snapshot_id"]),
            "snapshot_started_at": pd.Timestamp(
                metadata["snapshot_started_at"]
            ).isoformat(),
            "computed_at": available_at.isoformat(),
            "feature_available_at": available_at.isoformat(),
            "decision_time": available_at.isoformat(),
            "implementation_path": "src/quant/eda/features/ohlc_snapshot.py",
            "implementation_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            "research_status": "ENGINEERED_FEATURE; snapshot-scoped descriptive transform; not statistically validated or approved for prediction.",
        }
    )
    return result


def write_live_close_location_snapshot(path: str) -> dict[str, Any]:
    """Write a deterministic JSON artifact containing value, timing and lineage."""
    result = build_live_close_location_snapshot()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build one read-only XAUUSD OHLC snapshot feature"
    )
    parser.add_argument(
        "output", help="JSON artifact path for value and source lineage"
    )
    args = parser.parse_args()
    artifact = write_live_close_location_snapshot(args.output)
    print(
        json.dumps(
            {
                key: artifact[key]
                for key in (
                    "feature_id",
                    "feature_value",
                    "dependency_date",
                    "database_snapshot_id",
                    "computed_at",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
