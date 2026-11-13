"""Inventory research-relevant warehouse relations without exporting source rows."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import get_engine
from quant.eda.features.contracts import _frame_digest


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/quant/phase80"
KEYS = {
    "cot_positioning": ["commodity", "market_name", "report_date"],
    "macro_indicators": ["series_id", "obs_date"],
    "market_prices": ["symbol", "trade_date"],
    "quant_daily_features": ["trade_date"],
    "view_gold_eda_daily": ["trade_date"],
}


def sha(value):
    if isinstance(value, Path):
        value = value.read_bytes()
    elif isinstance(value, str):
        value = value.encode()
    return hashlib.sha256(value).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = {"phase": 80, "classification": "INTERNAL_READ_ONLY_WAREHOUSE_INVENTORY",
                 "generated_at_utc": datetime.now(timezone.utc).isoformat(), "database": "quant_warehouse",
                 "schemas_in_scope": [], "relations": [],
                 "extraction_policy": "One REPEATABLE READ READ ONLY transaction; no ingestion, source-row exports, or writes. Exact relation content digests and aggregate metadata only.",
                 "limitations": ["Source/vendor terms are unverified; owner-attested internal scope covers descriptive work only.",
                                "Source timestamps do not establish publication, bar completion, or point-in-time availability."]}
    fingerprints = {}
    with get_engine().connect() as connection:
        connection.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        snapshot_id = connection.execute(text("SELECT txid_current_snapshot()::text")).scalar_one()
        started = connection.execute(text("SELECT transaction_timestamp()")).scalar_one()
        read_only = connection.execute(text("SELECT current_setting('transaction_read_only')")).scalar_one()
        schemas = [r[0] for r in connection.execute(text(
            "SELECT schema_name FROM information_schema.schemata "
            "WHERE schema_name NOT IN ('pg_catalog','information_schema','pg_toast') ORDER BY 1"))]
        inventory["schemas_in_scope"] = schemas
        relations = connection.execute(text(
            "SELECT n.nspname,c.relname,c.relkind::text "
            "FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
            "WHERE n.nspname NOT IN ('pg_catalog','information_schema','pg_toast') "
            "AND c.relkind IN ('r','p','v','m','f') ORDER BY 1,2")).all()
        for schema, name, relkind in relations:
            if schema != "public":
                continue
            columns = connection.execute(text(
                "SELECT column_name,data_type,is_nullable FROM information_schema.columns "
                "WHERE table_schema=:schema AND table_name=:name ORDER BY ordinal_position"),
                {"schema": schema, "name": name}).all()
            colnames = [r[0] for r in columns]
            order = KEYS.get(name, colnames[:1])
            sql = f'SELECT {", ".join(chr(34)+c+chr(34) for c in colnames)} FROM "{schema}"."{name}" ORDER BY '
            sql += ", ".join(f'"{c}"' for c in order)
            frame = pd.read_sql(text(sql), connection)
            digest = _frame_digest(frame.loc[:, colnames])
            fingerprints[f"{schema}.{name}"] = digest
            date_col = next((c for c in ("trade_date", "obs_date", "report_date") if c in frame), None)
            dates = pd.to_datetime(frame[date_col], errors="coerce") if date_col else pd.Series(dtype="datetime64[ns]")
            entity_cols = {"market_prices": ["symbol"], "macro_indicators": ["series_id"],
                           "cot_positioning": ["commodity", "market_name"]}.get(name, [])
            entities = []
            groups = frame.groupby(entity_cols, dropna=False, sort=True) if entity_cols else [("ALL", frame)]
            for entity, part in groups:
                if not isinstance(entity, tuple):
                    entity = (entity,)
                d = pd.to_datetime(part[date_col], errors="coerce") if date_col else pd.Series(dtype="datetime64[ns]")
                gaps = d.sort_values().diff().dt.days.dropna()
                missing = {c: int(frame[c].isna().sum()) for c in colnames if frame[c].isna().any()}
                item = {entity_cols[i] if entity_cols else "entity": v for i, v in enumerate(entity)}
                item.update({"row_count": len(part),
                             "coverage_start": d.min().date().isoformat() if len(d.dropna()) else None,
                             "coverage_end": d.max().date().isoformat() if len(d.dropna()) else None,
                             "median_observation_gap_days": float(gaps.median()) if len(gaps) else None,
                             "modal_observation_gap_days": int(gaps.mode().iloc[0]) if len(gaps) and len(gaps.mode()) else None})
                entities.append(item)
            sources = sorted(str(v) for v in frame["source"].dropna().unique()) if "source" in frame else []
            relation = {"dataset_id": f"{schema}.{name}", "relation_type": {"r": "TABLE", "p": "PARTITIONED_TABLE", "v": "VIEW", "m": "MATERIALIZED_VIEW", "f": "FOREIGN_TABLE"}.get(relkind, relkind),
                        "query": sql, "ordering_key": order,
                        "source_labels": sources, "row_count": len(frame),
                        "date_column": date_col,
                        "coverage_start": dates.min().date().isoformat() if len(dates.dropna()) else None,
                        "coverage_end": dates.max().date().isoformat() if len(dates.dropna()) else None,
                        "content_sha256": digest,
                        "columns": [{"name": c, "data_type": typ, "nullable": nullable == "YES",
                                     "missing_count": int(frame[c].isna().sum())} for c, typ, nullable in columns],
                        "entity_coverage": entities}
            if name == "view_gold_eda_daily":
                relation["derived_from"] = "public.quant_daily_features (view; not an independent source cohort)"
            if name == "quant_daily_features":
                relation["derived_from"] = ["public.market_prices", "public.macro_indicators", "public.cot_positioning"]
            inventory["relations"].append(relation)
        if read_only != "on":
            connection.rollback()
            raise RuntimeError("Warehouse transaction was not read-only")
        connection.rollback()
    inventory["snapshot"] = {"snapshot_id": snapshot_id,
                             "transaction_started_at_utc": pd.Timestamp(started).isoformat(),
                             "transaction_read_only": True,
                             "relation_ordering_keys": KEYS,
                             "relation_fingerprints_sha256": fingerprints}
    path = OUT / "warehouse_inventory.json"
    path.write_text(json.dumps(inventory, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"inventory": str(path.relative_to(ROOT)), "snapshot_id": snapshot_id,
                      "relations": len(inventory["relations"]),
                      "tables": sum(x["relation_type"] == "TABLE" for x in inventory["relations"]),
                      "views": sum(x["relation_type"] == "VIEW" for x in inventory["relations"]),
                      "sha256": sha(path)}, indent=2))


if __name__ == "__main__":
    main()
