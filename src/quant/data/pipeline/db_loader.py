"""Publish the four validated CLEAN CSVs to the PostgreSQL warehouse atomically."""

import argparse
import os
from pathlib import Path
import sys
import uuid

import numpy as np
import pandas as pd
from sqlalchemy import BigInteger, Boolean, Date, String, create_engine, inspect, text
from sqlalchemy.dialects.postgresql import DOUBLE_PRECISION
from sqlalchemy.engine import Engine

from quant.data.pipeline.clean_pipeline import (
    CORE_MEASUREMENTS, WIDE_COLUMNS,
)


MARKET_COLUMNS = (
    "trade_date", "symbol", "open", "high", "low", "close", "adj_close",
    "volume", "price_status", "ohlc_valid", "volume_status", "source", "source_timestamp_th", "ingested_at",
)
MACRO_COLUMNS = ("obs_date", "series_id", "value", "value_status",
                 "source", "ingested_at", "source_obs_date")
COT_COLUMNS = (
    "report_date", "commodity", "market_name", "open_interest", "net_speculative_position",
    "noncomm_long", "noncomm_short", "noncomm_spread", "comm_long", "comm_short",
    "reportable_long", "reportable_short", "nonreportable_long", "nonreportable_short", "source", "ingested_at",
)
TABLES = (
    ("quant_daily_features.csv", "quant_daily_features", WIDE_COLUMNS, ("trade_date",)),
    ("cleaned_market_prices.csv", "market_prices", MARKET_COLUMNS,
     ("symbol", "trade_date")),
    ("cleaned_macro_indicators.csv", "macro_indicators", MACRO_COLUMNS,
     ("series_id", "obs_date")),
    ("cleaned_cot_positioning.csv", "cot_positioning", COT_COLUMNS,
     ("commodity", "report_date")),
)
DATE_COLUMNS = {"trade_date", "obs_date", "report_date"}
INTEGER_COLUMNS = {"volume", "open_interest", "net_speculative_position",
                   "noncomm_long", "noncomm_short", "noncomm_spread", "comm_long",
                   "comm_short", "reportable_long", "reportable_short",
                   "nonreportable_long", "nonreportable_short"}
BOOLEAN_COLUMNS = {"ohlc_valid", "gold_ohlc_valid"}
TEXT_COLUMNS = {"symbol", "series_id", "commodity", "source", "market_name", "ingested_at", "price_status", "volume_status",
                "value_status", "source_timestamp_th", "gold_volume_status",
                "market_availability_status", "outlier_review_status", "feature_status"}


def load_env_file() -> None:
    """Read warehouse settings from the repository .env when not already set."""
    root_dir = Path(__file__).resolve().parents[4]
    env_file = root_dir / ".env"
    if env_file.exists():
        with env_file.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    key, value = key.strip(), value.strip().strip("\"'")
                    if key not in os.environ:
                        os.environ[key] = value


def _column_type(name):
    if name in DATE_COLUMNS or name.endswith("_obs_date"):
        return Date()
    if name in INTEGER_COLUMNS or name.endswith("_age_days"):
        return BigInteger()
    if (name in BOOLEAN_COLUMNS or name.endswith("_is_carried") or
            name.endswith("_skipped_null_period")):
        return Boolean()
    if name in TEXT_COLUMNS or name.endswith("_availability_status"):
        return String(128 if name in ("feature_status", "ingested_at") else 64)
    if name in CORE_MEASUREMENTS or name in (
            "gold_return_1d", "sp500_return_1d",
            "open", "high", "low", "close", "adj_close", "value"):
        return DOUBLE_PRECISION()
    raise ValueError(f"No warehouse type declared for column {name}")


class WarehouseLoader:
    def __init__(self, host=None, port=None, database=None, user=None,
                 password=None, cleaned_dir=None):
        load_env_file()
        self.user = user or os.getenv("WAREHOUSE_USER", "quant")
        self.password = password or os.getenv("WAREHOUSE_PASSWORD", "quant_password")
        self.host = host or os.getenv("WAREHOUSE_HOST", "127.0.0.1")
        self.port = int(port or os.getenv("WAREHOUSE_PORT", "5433"))
        self.database = database or os.getenv("WAREHOUSE_DB", "quant_warehouse")
        self.conn_str = (f"postgresql+psycopg2://{self.user}:{self.password}@"
                         f"{self.host}:{self.port}/{self.database}")
        self.engine: Engine | None = None
        base = Path(__file__).resolve().parents[1]
        self.cleaned_dir = Path(cleaned_dir) if cleaned_dir else base / "cleaned"

    def get_engine(self) -> Engine:
        if self.engine is None:
            self.engine = create_engine(
                self.conn_str, connect_args={"connect_timeout": 3}, pool_pre_ping=True)
        return self.engine

    def check_connection(self) -> bool:
        try:
            with self.get_engine().connect() as conn:
                conn.execute(text("SELECT 1"))
            print(f"[Warehouse] Connected to {self.host}:{self.port}/{self.database}")
            return True
        except Exception as exc:
            print(f"[Warehouse] Connection failed: {exc}")
            return False

    @staticmethod
    def _read_contract(csv_path, columns, key):
        if not csv_path.is_file():
            raise FileNotFoundError(f"Required cleaned dataset missing: {csv_path}")
        frame = pd.read_csv(csv_path)
        if frame.empty or tuple(frame.columns) != tuple(columns):
            raise ValueError(f"{csv_path.name}: empty or mismatched column contract")
        if frame[list(key)].isna().any().any() or frame.duplicated(list(key)).any():
            raise ValueError(f"{csv_path.name}: invalid or duplicate primary key")
        if csv_path.name == "cleaned_macro_indicators.csv":
            if (frame.drop(columns="value").isna().any().any() or
                    not frame["value_status"].isin(("observed", "source_missing")).all() or
                    not frame["value"].isna().eq(
                        frame["value_status"].eq("source_missing")).all()):
                raise ValueError(f"{csv_path.name}: invalid macro source-null contract")
        elif frame.isna().any().any():
            raise ValueError(f"{csv_path.name}: CLEAN CSV has unexpected nulls")
        for column in frame.columns:
            if column in DATE_COLUMNS or column.endswith("_obs_date"):
                parsed = pd.to_datetime(frame[column], errors="coerce")
                if parsed.isna().any():
                    raise ValueError(f"{csv_path.name}: invalid {column}")
                frame[column] = parsed.dt.date
            elif isinstance(_column_type(column), BigInteger):
                values = pd.to_numeric(frame[column], errors="coerce")
                if values.notna().sum() != frame[column].notna().sum():
                    raise ValueError(f"{csv_path.name}: invalid integer {column}")
                frame[column] = values.astype("Int64")
            elif isinstance(_column_type(column), DOUBLE_PRECISION):
                values = pd.to_numeric(frame[column], errors="coerce")
                if values.notna().sum() != frame[column].notna().sum() or not np.isfinite(
                        values.dropna().to_numpy(dtype=float)).all():
                    raise ValueError(f"{csv_path.name}: invalid numeric {column}")
                frame[column] = values.astype(float)
            elif isinstance(_column_type(column), Boolean):
                if not pd.api.types.is_bool_dtype(frame[column]):
                    raise ValueError(f"{csv_path.name}: invalid boolean {column}")
        return frame

    @staticmethod
    def _validate_staged(conn, table, frame, columns, key):
        actual_columns = [item["name"] for item in inspect(conn).get_columns(table)]
        if actual_columns != list(columns):
            raise ValueError(f"{table}: warehouse columns differ from CSV")
        metadata = inspect(conn).get_columns(table)
        is_macro = table == "macro_indicators" or table.startswith("stg_macro_indicators_")
        for item in metadata:
            expected = _column_type(item["name"])
            if item["type"].python_type is not expected.python_type:
                raise ValueError(f"{table}: warehouse type differs for {item['name']}")
            if isinstance(expected, String) and item["type"].length != expected.length:
                raise ValueError(f"{table}: warehouse text length differs for {item['name']}")
            expected_nullable = is_macro and item["name"] == "value"
            if item["nullable"] != expected_nullable:
                raise ValueError(f"{table}: unexpected nullability for {item['name']}")
        actual_rows = conn.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar_one()
        if actual_rows != len(frame):
            raise ValueError(f"{table}: row count {actual_rows} differs from CSV {len(frame)}")
        null_queries = ", ".join(
            f'COUNT(*) FILTER (WHERE "{column}" IS NULL)' for column in columns)
        db_nulls = conn.execute(text(f'SELECT {null_queries} FROM "{table}"')).one()
        csv_nulls = tuple(int(frame[column].isna().sum()) for column in columns)
        if tuple(db_nulls) != csv_nulls:
            raise ValueError(f"{table}: null counts differ from CSV")
        if is_macro:
            inconsistent = conn.execute(text(
                f'SELECT COUNT(*) FROM "{table}" WHERE '
                "value_status NOT IN ('observed', 'source_missing') OR "
                "(value IS NULL) <> (value_status = 'source_missing')"
            )).scalar_one()
            if inconsistent:
                raise ValueError(f"{table}: invalid macro source-null status")
        date_column = next(column for column in columns if column in DATE_COLUMNS)
        db_range = conn.execute(text(
            f'SELECT MIN("{date_column}"), MAX("{date_column}") FROM "{table}"')).one()
        csv_range = (frame[date_column].min(), frame[date_column].max())
        if tuple(db_range) != csv_range:
            raise ValueError(f"{table}: date range differs from CSV")
        quoted_key = ", ".join('"' + column + '"' for column in key)
        db_keys = pd.read_sql(text(f'SELECT {quoted_key} FROM "{table}"'), conn)
        csv_keys = set(map(tuple, frame[list(key)].astype(str).to_numpy()))
        db_key_set = set(map(tuple, db_keys.astype(str).to_numpy()))
        if db_key_set != csv_keys:
            raise ValueError(f"{table}: primary-key set differs from CSV")

    def init_tables(self) -> None:
        """Check a current schema; load_all performs transactional migrations."""
        with self.get_engine().connect() as conn:
            present = set(inspect(conn).get_table_names())
            for _, target, columns, _ in TABLES:
                if target not in present:
                    raise ValueError(f"{target} does not exist; run --load-all to initialize")
                actual = [item["name"] for item in inspect(conn).get_columns(target)]
                if actual != list(columns):
                    raise ValueError(f"{target} uses a legacy schema; run --load-all to migrate")
        print("[Warehouse] Four active table schemas match the CLEAN contract.")

    def load_all(self) -> None:
        """Stage, validate and replace all four tables in one PostgreSQL transaction."""
        datasets = [(name, table, columns, key,
                     self._read_contract(self.cleaned_dir / name, columns, key))
                    for name, table, columns, key in TABLES]
        run_id = uuid.uuid4().hex[:10]
        with self.get_engine().begin() as conn:
            for _, target, columns, key, frame in datasets:
                stage = f"stg_{target}_{run_id}"
                frame.to_sql(stage, conn, index=False, if_exists="fail",
                             dtype={column: _column_type(column) for column in columns},
                             chunksize=2000)
                quoted_key = ", ".join('"' + column + '"' for column in key)
                conn.execute(text(
                    f'ALTER TABLE "{stage}" ADD PRIMARY KEY '
                    f'({quoted_key})'))
                for column in columns:
                    if target == "macro_indicators" and column == "value":
                        continue
                    conn.execute(text(
                        f'ALTER TABLE "{stage}" ALTER COLUMN "{column}" SET NOT NULL'))
                if target == "macro_indicators":
                    conn.execute(text(
                        f'ALTER TABLE "{stage}" ADD CONSTRAINT chk_macro_source_missing '
                        "CHECK (value_status IN ('observed', 'source_missing') AND "
                        "(value IS NULL) = (value_status = 'source_missing'))"))
                self._validate_staged(conn, stage, frame, columns, key)

            # The view depends on the old feature table OID. Drop it inside the
            # transaction before swapping tables; rollback restores it on failure.
            conn.execute(text('DROP VIEW IF EXISTS view_gold_eda_daily'))
            present = set(inspect(conn).get_table_names())
            for _, target, _, _, _ in datasets:
                if target in present:
                    conn.execute(text(
                        f'ALTER TABLE "{target}" RENAME TO "old_{target}_{run_id}"'))
                conn.execute(text(
                    f'ALTER TABLE "stg_{target}_{run_id}" RENAME TO "{target}"'))
            for _, target, columns, key, frame in datasets:
                self._validate_staged(conn, target, frame, columns, key)
                if target in present:
                    conn.execute(text(f'DROP TABLE "old_{target}_{run_id}"'))

            # Performance Optimization: B-Tree Indexes for fast EDA queries
            indexes = [
                'CREATE INDEX IF NOT EXISTS idx_market_prices_sym_date ON market_prices (symbol, trade_date);',
                'CREATE INDEX IF NOT EXISTS idx_market_prices_date ON market_prices (trade_date);',
                'CREATE INDEX IF NOT EXISTS idx_macro_indicators_series_date ON macro_indicators (series_id, obs_date);',
                'CREATE INDEX IF NOT EXISTS idx_cot_positioning_rep_date ON cot_positioning (report_date);',
                'CREATE INDEX IF NOT EXISTS idx_features_trade_date ON quant_daily_features (trade_date);',
            ]
            for idx_sql in indexes:
                conn.execute(text(idx_sql))

            # Analytical View for instant EDA queries
            view_sql = """
            CREATE OR REPLACE VIEW view_gold_eda_daily AS
            SELECT
                f.trade_date,
                f.gold_close AS spot_gold_close,
                f.silver_close AS spot_silver_close,
                ROUND((f.gold_close / NULLIF(f.silver_close, 0))::numeric, 4) AS gold_silver_ratio,
                f.sp500_close,
                f.sp500_close_obs_date,
                f.sp500_close_age_days,
                f.sp500_close_is_carried,
                f.vix_close,
                f.vix_close_obs_date,
                f.vix_close_is_carried,
                f.dxy_close,
                f.dxy_close_obs_date,
                f.dxy_close_is_carried,
                f.fed_funds_rate,
                f.real_yield_10y,
                f.real_yield_10y_obs_date,
                f.real_yield_10y_is_carried,
                f.cpi,
                f.cpi_obs_date,
                f.cpi_skipped_null_period,
                f.gold_return_1d,
                f.sp500_return_1d,
                f.feature_status
            FROM quant_daily_features f;
            """
            conn.execute(text(view_sql))

        for _, target, _, _, frame in datasets:
            print(f"[Warehouse] {target}: {len(frame):,} rows, "
                  f"{int(frame.isna().sum().sum()):,} null cells")
        print("[Warehouse] Four active tables published in one transaction.")


def main() -> None:
    parser = argparse.ArgumentParser(description="PostgreSQL warehouse loader")
    parser.add_argument("--check-connection", action="store_true")
    parser.add_argument("--init-tables", action="store_true")
    parser.add_argument("--load-all", action="store_true")
    args = parser.parse_args()
    loader = WarehouseLoader()
    if args.check_connection:
        if not loader.check_connection():
            sys.exit(1)
    elif args.init_tables:
        loader.init_tables()
    else:
        loader.load_all()


if __name__ == "__main__":
    main()
