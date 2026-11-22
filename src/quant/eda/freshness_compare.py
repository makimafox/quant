"""Compare allowlisted metadata from aggregate warehouse freshness artifacts."""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


_SYMBOL_FIELDS = (
    "date_start",
    "date_end",
    "row_count",
    "latest_row_ingested_at_utc",
    "identity_hash",
    "series_input_sha256",
    "duplicate_count",
    "invalid_ohlc_count",
)


def _validate_inventory(inventory: Mapping[str, Any], label: str) -> dict[str, Any]:
    if inventory.get("read_only") is not True:
        raise ValueError(f"{label} inventory must be marked read-only")
    if inventory.get("raw_rows_persisted") is not False:
        raise ValueError(f"{label} inventory must confirm raw rows were not persisted")
    snapshot = inventory.get("database_snapshot_id")
    symbols = inventory.get("symbols")
    if not isinstance(snapshot, str) or not snapshot.strip():
        raise ValueError(f"{label} inventory lacks a database snapshot ID")
    if not isinstance(symbols, Mapping) or not symbols:
        raise ValueError(f"{label} inventory lacks per-symbol aggregates")

    normalized: dict[str, dict[str, Any]] = {}
    for symbol, record in symbols.items():
        if (
            not isinstance(symbol, str)
            or not symbol.strip()
            or not isinstance(record, Mapping)
        ):
            raise ValueError(f"{label} inventory has an invalid symbol record")
        missing = [field for field in _SYMBOL_FIELDS if field not in record]
        if missing:
            raise ValueError(f"{label} inventory for {symbol} lacks fields: {missing}")
        for field in ("date_start", "date_end"):
            try:
                if date.fromisoformat(str(record[field])).isoformat() != record[field]:
                    raise ValueError
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{label} inventory for {symbol} has invalid {field}"
                ) from error
        for field in ("row_count", "duplicate_count", "invalid_ohlc_count"):
            value = record[field]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label} inventory for {symbol} has invalid {field}")
        for field in ("identity_hash", "series_input_sha256"):
            value = record[field]
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(
                    character not in "0123456789abcdef" for character in value.lower()
                )
            ):
                raise ValueError(f"{label} inventory for {symbol} has invalid {field}")
        normalized[symbol] = {field: record[field] for field in _SYMBOL_FIELDS}
    return {"database_snapshot_id": snapshot, "symbols": normalized}


def _compare_symbol(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, Any]:
    row_count_delta = after["row_count"] - before["row_count"]
    duplicate_delta = after["duplicate_count"] - before["duplicate_count"]
    invalid_delta = after["invalid_ohlc_count"] - before["invalid_ohlc_count"]
    date_advanced = after["date_end"] > before["date_end"]
    identity_changed = after["identity_hash"] != before["identity_hash"]
    input_hash_changed = after["series_input_sha256"] != before["series_input_sha256"]
    date_range_changed = (after["date_start"], after["date_end"]) != (
        before["date_start"],
        before["date_end"],
    )
    metadata_changed = any(
        after[field] != before[field]
        for field in (
            "latest_row_ingested_at_utc",
            "row_count",
            "duplicate_count",
            "invalid_ohlc_count",
        )
    )

    if identity_changed or duplicate_delta or invalid_delta:
        classification = "IDENTITY_OR_QUALITY_CHANGED"
    elif after["date_end"] < before["date_end"]:
        classification = "DATE_WATERMARK_REWOUND"
    elif date_advanced and not input_hash_changed:
        classification = "DATE_ADVANCED_WITH_UNCHANGED_INPUT_HASH"
    elif date_advanced and input_hash_changed:
        classification = "NEW_DATE_LABEL_AND_INPUT_CHANGE"
    elif input_hash_changed:
        classification = "INPUT_HASH_CHANGED_CAUSE_UNRESOLVED"
    elif date_range_changed or metadata_changed:
        classification = "SUMMARY_METADATA_CHANGED"
    else:
        classification = "UNCHANGED"

    return {
        "classification": classification,
        "before": dict(before),
        "after": dict(after),
        "row_count_delta": row_count_delta,
        "duplicate_count_delta": duplicate_delta,
        "invalid_ohlc_count_delta": invalid_delta,
        "date_label_advanced": date_advanced,
        "identity_hash_changed": identity_changed,
        "series_input_hash_changed": input_hash_changed,
    }


def compare_warehouse_inventories(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare two read-only aggregate inventories; never infer why a hash changed."""
    baseline = _validate_inventory(before, "before")
    current = _validate_inventory(after, "after")
    before_symbols = baseline["symbols"]
    after_symbols = current["symbols"]
    comparisons: dict[str, Any] = {}

    for symbol in sorted(set(before_symbols) | set(after_symbols)):
        if symbol not in before_symbols:
            comparisons[symbol] = {
                "classification": "SYMBOL_ADDED",
                "before": None,
                "after": after_symbols[symbol],
            }
        elif symbol not in after_symbols:
            comparisons[symbol] = {
                "classification": "SYMBOL_MISSING_FROM_CURRENT_INVENTORY",
                "before": before_symbols[symbol],
                "after": None,
            }
        else:
            comparisons[symbol] = _compare_symbol(
                before_symbols[symbol], after_symbols[symbol]
            )

    changed = any(
        item["classification"] != "UNCHANGED" for item in comparisons.values()
    )
    return {
        "schema_version": "1.0.0",
        "status": "OBSERVED_CHANGE" if changed else "NO_OBSERVED_CHANGE",
        "comparison_scope": "aggregate warehouse metadata only; source field values excluded",
        "before_database_snapshot_id": baseline["database_snapshot_id"],
        "after_database_snapshot_id": current["database_snapshot_id"],
        "symbols": comparisons,
        "cause_limit": "An input hash change does not identify which field changed or why.",
    }


def _read_inventory(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"inventory must be a JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="baseline warehouse_inventory.json")
    parser.add_argument("after", type=Path, help="current warehouse_inventory.json")
    parser.add_argument(
        "--output", type=Path, help="write comparison JSON; defaults to stdout"
    )
    args = parser.parse_args()
    result = compare_warehouse_inventories(
        _read_inventory(args.before), _read_inventory(args.after)
    )
    result["before_artifact_sha256"] = hashlib.sha256(
        args.before.read_bytes()
    ).hexdigest()
    result["after_artifact_sha256"] = hashlib.sha256(
        args.after.read_bytes()
    ).hexdigest()
    output = (
        json.dumps(
            result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
        )
        + "\n"
    )
    if args.output:
        if args.output.resolve() in {args.before.resolve(), args.after.resolve()}:
            parser.error("output path must differ from both input inventory paths")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
