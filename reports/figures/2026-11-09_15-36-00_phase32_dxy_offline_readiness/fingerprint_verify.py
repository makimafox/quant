"""Read-only Phase32 DXY schema/key/close fingerprint verifier.

No target, feature, forecast, model, or label is read or constructed. When run
later, a difference from the frozen contract exits nonzero before any study.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import json
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import get_engine

SCHEMA_SQL = """SELECT table_schema,table_name,column_name,ordinal_position,data_type,udt_name,is_nullable
FROM information_schema.columns WHERE table_schema='public' AND table_name='market_prices'
ORDER BY ordinal_position"""
ROWS_SQL = """SELECT trade_date,symbol,close,source,provider_symbol,source_exchange,source_interval
FROM public.market_prices WHERE symbol=:symbol ORDER BY trade_date ASC,symbol ASC"""
START_SQL = """SELECT current_database() database_name,current_setting('transaction_isolation') isolation,
current_setting('transaction_read_only') read_only,txid_current_snapshot()::text snapshot_id,
transaction_timestamp() transaction_started_at,clock_timestamp() wall_clock_at_start"""
PRIMARY_KEY_SQL = """SELECT kcu.column_name,kcu.ordinal_position
FROM information_schema.table_constraints tc
JOIN information_schema.key_column_usage kcu
  ON tc.constraint_name=kcu.constraint_name AND tc.table_schema=kcu.table_schema
WHERE tc.table_schema='public' AND tc.table_name='market_prices' AND tc.constraint_type='PRIMARY KEY'
ORDER BY kcu.ordinal_position"""
END_SQL = """SELECT current_setting('transaction_isolation') isolation,current_setting('transaction_read_only') read_only,
txid_current_snapshot()::text snapshot_id,clock_timestamp() wall_clock_at_end"""


def _iso_day(value: object) -> str:
    if isinstance(value, datetime):
        value = value.date()
    if isinstance(value, date):
        return value.isoformat()
    parsed = pd.Timestamp(value)
    if pd.isna(parsed):
        raise ValueError("trade_date must be present")
    return parsed.date().isoformat()


def canonical_fingerprints(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Hash rows in query order; reject duplicates or disorder instead of sorting."""
    if not rows:
        raise ValueError("source rows must not be empty")
    dates = [_iso_day(row["trade_date"]) for row in rows]
    symbols = [str(row["symbol"]) for row in rows]
    if len(set(zip(symbols, dates))) != len(rows):
        raise ValueError("duplicate (symbol, trade_date) source key")
    if any(left >= right for left, right in zip(dates, dates[1:])):
        raise ValueError("trade_date rows must be strictly increasing in query order")
    if len(set(symbols)) != 1 or symbols[0] != "DX-Y.NYB":
        raise ValueError("source rows do not have one exact DX-Y.NYB symbol identity")
    key_bytes = "".join(day + "\n" for day in dates).encode("utf-8")
    close_lines: list[str] = []
    for day, row in zip(dates, rows):
        raw = row.get("close")
        try:
            close = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("close must be numeric") from exc
        if not math.isfinite(close) or close <= 0:
            raise ValueError("close must be finite and positive")
        close_lines.append(f"{day}\t{format(close, '.17g')}\n")
    close_bytes = "".join(close_lines).encode("utf-8")
    return {
        "row_count": len(rows),
        "first_date": dates[0],
        "last_date": dates[-1],
        "date_key_sha256": hashlib.sha256(key_bytes).hexdigest(),
        "ordered_close_sha256": hashlib.sha256(close_bytes).hexdigest(),
    }


def assert_expected_fingerprints(actual: Mapping[str, object], expected: Mapping[str, object]) -> None:
    for field in ("row_count", "first_date", "last_date", "date_key_sha256", "ordered_close_sha256"):
        if actual.get(field) != expected.get(field):
            raise ValueError(f"frozen source fingerprint mismatch for {field}")


def assert_expected_schema(actual: Sequence[Mapping[str, object]], expected: Sequence[Mapping[str, object]]) -> None:
    if list(actual) != list(expected):
        raise ValueError("frozen market_prices schema mismatch")


def assert_expected_labels(rows: Sequence[Mapping[str, object]], expected: Mapping[str, str]) -> None:
    for field, expected_value in expected.items():
        observed = {str(row[field]) for row in rows}
        if observed != {expected_value}:
            raise ValueError(f"frozen source metadata mismatch for {field}")


def verify_current(contract_path: Path) -> dict[str, object]:
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    expected = contract["source_fingerprint"]
    symbol = contract["source_identity"]["symbol"]
    engine = get_engine()
    with engine.connect() as connection:
        tx = connection.begin()
        try:
            connection.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
            before = dict(connection.execute(text(START_SQL)).mappings().one())
            if before["isolation"] != "repeatable read" or before["read_only"] != "on":
                raise ValueError("database connection did not establish repeatable-read read-only mode")
            schema = pd.read_sql(text(SCHEMA_SQL), connection).to_dict("records")
            assert_expected_schema(schema, contract["source_identity"]["ordered_schema"])
            primary_key = pd.read_sql(text(PRIMARY_KEY_SQL), connection).column_name.tolist()
            if primary_key != contract["source_identity"]["primary_key"]:
                raise ValueError("frozen market_prices primary key mismatch")
            rows = pd.read_sql(text(ROWS_SQL), connection, params={"symbol": symbol}).to_dict("records")
            actual = canonical_fingerprints(rows)
            expected_labels = contract["source_identity"]["observed_labels"]
            assert_expected_labels(rows, expected_labels)
            end = dict(connection.execute(text(END_SQL)).mappings().one())
            if (end["isolation"] != "repeatable read" or end["read_only"] != "on"
                    or end["snapshot_id"] != before["snapshot_id"]):
                raise ValueError("database snapshot/read-only state changed during verification")
            tx.commit()
        except Exception:
            tx.rollback()
            raise
    assert_expected_fingerprints(actual, expected)
    actual["snapshot_id"] = before["snapshot_id"]
    actual["stable_repeatable_read_read_only"] = True
    actual["matches_frozen_contract"] = True
    return actual


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_current(args.contract), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
