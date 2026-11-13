"""Single read-only inventory of the complete current quant_warehouse cohort."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import get_engine
from quant.eda.features.contracts import _frame_digest

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/quant/phase83"
EXCLUDED_SCHEMAS = ("pg_catalog", "information_schema", "pg_toast")
DATE_NAMES = ("trade_date", "obs_date", "report_date", "observation_timestamp", "timestamp", "date")
ENTITY_NAMES = ("symbol", "series_id", "commodity", "instrument_id", "contract", "ticker")
NATURAL_KEYS = {
    ("public", "market_prices"): ("symbol", "trade_date"),
    ("public", "macro_indicators"): ("series_id", "obs_date"),
    ("public", "cot_positioning"): ("commodity", "market_name", "report_date"),
    ("public", "quant_daily_features"): ("trade_date",),
    ("public", "view_gold_eda_daily"): ("trade_date",),
}
RELATION_KIND = {"r":"TABLE","p":"PARTITIONED_TABLE","v":"VIEW","m":"MATERIALIZED_VIEW","f":"FOREIGN_TABLE"}


def q(connection, name: str) -> str:
    return connection.dialect.identifier_preparer.quote(name)


def metadata_for(connection, schema: str, table: str) -> list[tuple[str,str,str]]:
    return connection.execute(text(
        "SELECT column_name,data_type,is_nullable FROM information_schema.columns "
        "WHERE table_schema=:schema AND table_name=:table ORDER BY ordinal_position"),
        {"schema":schema,"table":table}).all()


def main() -> None:
    inventory = {
        "phase":83,"classification":"INTERNAL_READ_ONLY_WAREHOUSE_INVENTORY",
        "generated_at_utc":datetime.now(timezone.utc).isoformat(),"database":"quant_warehouse",
        "transaction":{"isolation":"REPEATABLE READ READ ONLY","transaction_read_only":None,"snapshot_id":None,"started_at_utc":None},
        "catalog_scope":{"schemas":[],"relation_count":0,"relation_kinds":["TABLE","PARTITIONED_TABLE","VIEW","MATERIALIZED_VIEW","FOREIGN_TABLE"]},
        "relations":[],"source_rows_persisted":False,"external_downloads":False,"ingestion_triggered":False,
        "limitations":["The owner-attested authorization covers descriptive statistics and feature engineering, not predictive modeling or target construction.","Stored date and ingestion columns do not establish source publication or first-availability time."]}
    with get_engine().connect() as connection:
        connection.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        snap = connection.execute(text("SELECT txid_current_snapshot()::text")).scalar_one()
        started = connection.execute(text("SELECT transaction_timestamp()")).scalar_one()
        readonly = connection.execute(text("SELECT current_setting('transaction_read_only')")).scalar_one()
        schemas = connection.execute(text(
            "SELECT schema_name FROM information_schema.schemata "
            "WHERE schema_name NOT IN ('pg_catalog','information_schema','pg_toast') ORDER BY 1")).scalars().all()
        relations = connection.execute(text(
            "SELECT n.nspname,c.relname,c.relkind::text "
            "FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
            "WHERE n.nspname NOT IN ('pg_catalog','information_schema','pg_toast') "
            "AND c.relkind IN ('r','p','v','m','f') ORDER BY 1,2")).all()
        inventory["transaction"] = {"isolation":"REPEATABLE READ READ ONLY","transaction_read_only":readonly,"snapshot_id":snap,"started_at_utc":pd.Timestamp(started).isoformat()}
        inventory["catalog_scope"].update({"schemas":list(schemas),"relation_count":len(relations)})
        for schema, table, kind in relations:
            columns = metadata_for(connection,schema,table)
            colnames = [x[0] for x in columns]
            key = list(NATURAL_KEYS.get((schema,table), ()))
            if not key:
                # Primary key order is preferred; fall back to all columns for stable hashing.
                pk = connection.execute(text(
                    "SELECT a.attname FROM pg_index i JOIN pg_attribute a "
                    "ON a.attrelid=i.indrelid AND a.attnum=ANY(i.indkey) "
                    "WHERE i.indrelid=to_regclass(:relation) AND i.indisprimary ORDER BY array_position(i.indkey,a.attnum)"),
                    {"relation":f'"{schema}"."{table}"'}).scalars().all()
                key = list(pk) if pk else colnames
            query = f"SELECT {', '.join(q(connection,c) for c in colnames)} FROM {q(connection,schema)}.{q(connection,table)} ORDER BY {', '.join(q(connection,c) for c in key)}"
            frame = pd.read_sql(text(query),connection)
            digest = _frame_digest(frame.loc[:,colnames])
            datecol = next((c for c in DATE_NAMES if c in colnames),None)
            entitycols = [c for c in ENTITY_NAMES if c in colnames]
            entitycols = entitycols[:2] if "commodity" in entitycols and "market_name" in entitycols else entitycols[:1]
            missing = {c:int(frame[c].isna().sum()) for c in colnames if frame[c].isna().any()}
            series=[]
            if entitycols:
                grouped=frame.groupby(entitycols,dropna=False,sort=True)
                for ident,part in grouped:
                    vals=ident if isinstance(ident,tuple) else (ident,)
                    info={entitycols[i]:str(v) for i,v in enumerate(vals)}
                    if datecol:
                        dates=pd.to_datetime(part[datecol],errors="coerce").dropna().sort_values()
                        gaps=dates.diff().dt.total_seconds().div(86400).dropna()
                        info.update({"row_count":len(part),"coverage_start":dates.min().isoformat() if len(dates) else None,"coverage_end":dates.max().isoformat() if len(dates) else None,"median_gap_days":float(gaps.median()) if len(gaps) else None,"modal_gap_days":float(gaps.mode().iloc[0]) if len(gaps) and len(gaps.mode()) else None})
                    series.append(info)
            src=sorted(str(x) for x in frame["source"].dropna().unique()) if "source" in colnames else []
            lineage=None
            if kind in ("v","m"):
                lineage=connection.execute(text("SELECT pg_get_viewdef(to_regclass(:relation),true)"),{"relation":f'"{schema}"."{table}"'}).scalar_one_or_none()
            inventory["relations"].append({"dataset_id":f"{schema}.{table}","relation_type":RELATION_KIND.get(kind,kind),"row_count":len(frame),"ordering_key":key,"date_column":datecol,"coverage_start":str(pd.to_datetime(frame[datecol],errors="coerce").min()) if datecol and len(frame) else None,"coverage_end":str(pd.to_datetime(frame[datecol],errors="coerce").max()) if datecol and len(frame) else None,"columns":[{"name":c,"data_type":t,"nullable":nullable=="YES","missing_count":int(frame[c].isna().sum())} for c,t,nullable in columns],"missingness":missing,"source_labels":src,"series":series,"content_sha256":digest,"query":query,"view_definition":lineage})
        if readonly!="on":
            connection.rollback(); raise RuntimeError("warehouse transaction is not read-only")
        connection.rollback()
    relation_hashes={r["dataset_id"]:r["content_sha256"] for r in inventory["relations"]}
    inventory["snapshot_manifest"]={"snapshot_id":inventory["transaction"]["snapshot_id"],"relation_hashes_sha256":relation_hashes,"source_rows_persisted":False,"hash_method":"quant.eda.features.contracts._frame_digest over complete relation rows and columns, ordered by natural/primary key"}
    (OUT/"warehouse_inventory.json").write_text(json.dumps(inventory,indent=2,allow_nan=False)+"\n")
    (OUT/"snapshot_manifest.json").write_text(json.dumps(inventory["snapshot_manifest"],indent=2,allow_nan=False)+"\n")
    print(json.dumps({"snapshot_id":inventory["transaction"]["snapshot_id"],"read_only":readonly,"schemas":schemas,"relation_count":len(relations),"relations":relation_hashes},indent=2))

if __name__=="__main__": main()
