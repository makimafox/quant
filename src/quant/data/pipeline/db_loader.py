"""PostgreSQL Database Loader for Quant Research.

Loads cleaned datasets from src/quant/data/cleaned/ into dedicated PostgreSQL Warehouse.
Configured via .env variables (WAREHOUSE_USER, WAREHOUSE_PASSWORD, WAREHOUSE_DB, WAREHOUSE_PORT).

Usage as CLI:
    python -m quant.data.pipeline.db_loader --check-connection
    python -m quant.data.pipeline.db_loader --load-all
"""

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Dict
import pandas as pd
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.engine import Engine


def load_env_file() -> None:
    """Load key-value pairs from .env into os.environ if not already present."""
    root_dir = Path(__file__).resolve().parents[4]  # src/quant/data/pipeline -> root
    env_file = root_dir / ".env"
    if env_file.exists():
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip().strip("\"'")
                    if k not in os.environ:
                        os.environ[k] = v


class WarehouseLoader:
    """Manages connection, DDL tables, and high-performance ingestion into PostgreSQL Warehouse."""

    def __init__(
        self,
        host: str | None = None,
        port: int | str | None = None,
        database: str | None = None,
        user: str | None = None,
        password: str | None = None,
        cleaned_dir: Path | str | None = None,
    ):
        load_env_file()

        self.user = user or os.getenv("WAREHOUSE_USER", "quant")
        self.password = password or os.getenv("WAREHOUSE_PASSWORD", "quant_password")
        self.host = host or os.getenv("WAREHOUSE_HOST", "127.0.0.1")
        self.port = int(port or os.getenv("WAREHOUSE_PORT", "5433"))
        self.database = database or os.getenv("WAREHOUSE_DB", "quant_warehouse")

        self.conn_str = f"postgresql+psycopg2://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"
        self.engine: Engine | None = None

        base_path = Path(__file__).resolve().parents[1]
        self.cleaned_dir = Path(cleaned_dir) if cleaned_dir else base_path / "cleaned"

    def get_engine(self) -> Engine:
        """Create and cache SQLAlchemy engine."""
        if self.engine is None:
            self.engine = create_engine(
                self.conn_str,
                connect_args={"connect_timeout": 3},
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
            )
        return self.engine

    def check_connection(self) -> bool:
        """Test connection to PostgreSQL Warehouse."""
        try:
            engine = self.get_engine()
            with engine.connect() as conn:
                result = conn.execute(text("SELECT version();")).fetchone()
                print(f"[Warehouse] Connected successfully to {self.host}:{self.port}/{self.database}")
                print(f"[Warehouse] PostgreSQL version: {result[0][:50]}...")
                return True
        except Exception as e:
            print(f"[Warehouse] Connection failed to {self.host}:{self.port}/{self.database} -> {e}")
            return False

    def init_tables(self) -> None:
        """Create required tables with Primary Keys and Indexes if not exist."""
        engine = self.get_engine()
        with engine.begin() as conn:
            # 1. quant_daily_features (Master Analytical Table)
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS quant_daily_features (
                    trade_date DATE PRIMARY KEY,
                    gold_close DOUBLE PRECISION,
                    gold_volume BIGINT,
                    sp500_close DOUBLE PRECISION,
                    sp500_volume BIGINT,
                    silver_close DOUBLE PRECISION,
                    silver_volume BIGINT,
                    copper_close DOUBLE PRECISION,
                    copper_volume BIGINT,
                    crude_oil_close DOUBLE PRECISION,
                    crude_oil_volume BIGINT,
                    brent_oil_close DOUBLE PRECISION,
                    natgas_close DOUBLE PRECISION,
                    vix_close DOUBLE PRECISION,
                    dxy_close DOUBLE PRECISION,
                    fed_funds_rate DOUBLE PRECISION,
                    treasury_2y DOUBLE PRECISION,
                    treasury_10y DOUBLE PRECISION,
                    real_yield_10y DOUBLE PRECISION,
                    corp_bond_spread DOUBLE PRECISION,
                    high_yield_spread DOUBLE PRECISION,
                    bbb_corp_spread DOUBLE PRECISION,
                    financial_stress_index DOUBLE PRECISION,
                    cpi DOUBLE PRECISION,
                    pce_price_index DOUBLE PRECISION,
                    unemployment_rate DOUBLE PRECISION,
                    m2_money_supply DOUBLE PRECISION,
                    gold_cot_net_spec BIGINT,
                    gold_cot_open_interest BIGINT,
                    yield_curve_10y_2y DOUBLE PRECISION,
                    gold_return_1d DOUBLE PRECISION,
                    sp500_return_1d DOUBLE PRECISION,
                    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_features_trade_date ON quant_daily_features (trade_date);
            """))

            # 2. cleaned_market_prices (Granular Market OHLCV)
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS market_prices (
                    symbol VARCHAR(32) NOT NULL,
                    trade_date DATE NOT NULL,
                    open DOUBLE PRECISION,
                    high DOUBLE PRECISION,
                    low DOUBLE PRECISION,
                    close DOUBLE PRECISION,
                    adj_close DOUBLE PRECISION,
                    volume BIGINT,
                    PRIMARY KEY (symbol, trade_date)
                );
                CREATE INDEX IF NOT EXISTS idx_market_sym_date ON market_prices (symbol, trade_date);
            """))

            # 3. cleaned_macro_indicators (Granular Macro Series)
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS macro_indicators (
                    series_id VARCHAR(32) NOT NULL,
                    obs_date DATE NOT NULL,
                    value DOUBLE PRECISION,
                    PRIMARY KEY (series_id, obs_date)
                );
                CREATE INDEX IF NOT EXISTS idx_macro_series_date ON macro_indicators (series_id, obs_date);
            """))

            # 4. cleaned_cot_positioning (Granular COT Report)
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS cot_positioning (
                    commodity VARCHAR(32) NOT NULL,
                    report_date DATE NOT NULL,
                    open_interest BIGINT,
                    net_speculative_position BIGINT,
                    noncomm_long BIGINT,
                    noncomm_short BIGINT,
                    noncomm_spread BIGINT,
                    comm_long BIGINT,
                    comm_short BIGINT,
                    reportable_long BIGINT,
                    reportable_short BIGINT,
                    nonreportable_long BIGINT,
                    nonreportable_short BIGINT,
                    PRIMARY KEY (commodity, report_date)
                );
                CREATE INDEX IF NOT EXISTS idx_cot_date ON cot_positioning (commodity, report_date);
            """))

        print("[Warehouse] Database tables & indexes verified successfully.")

    def load_table(self, csv_filename: str, target_table: str, conflict_target: str) -> int:
        """Load CSV into target table with Upsert handling."""
        csv_path = self.cleaned_dir / csv_filename
        if not csv_path.exists():
            print(f"  Warning: {csv_filename} not found in {self.cleaned_dir}, skipping.")
            return 0

        df = pd.read_csv(csv_path)
        engine = self.get_engine()

        print(f"\n-> Loading {csv_filename} ({len(df):,} rows) into '{target_table}'...")
        start_t = time.time()

        # Temporary staging table
        staging_table = f"stg_{target_table}"
        with engine.begin() as conn:
            df.to_sql(staging_table, conn, if_exists="replace", index=False)

            # Build Upsert SQL
            cols = [c for c in df.columns]
            col_list = ", ".join(cols)
            conflict_cols = [c.strip() for c in conflict_target.split(",")]
            update_cols = [c for c in cols if c not in conflict_cols]
            update_set = ", ".join([f"{c} = EXCLUDED.{c}" for c in update_cols])
            select_cols = [f"{c}::date" if "date" in c else c for c in cols]
            select_col_list = ", ".join(select_cols)

            upsert_sql = f"""
                INSERT INTO {target_table} ({col_list})
                SELECT {select_col_list} FROM {staging_table}
                ON CONFLICT ({conflict_target})
                DO UPDATE SET {update_set};
                DROP TABLE IF EXISTS {staging_table};
            """
            conn.execute(text(upsert_sql))

        elapsed = time.time() - start_t
        print(f"  Successfully upserted {len(df):,} rows into '{target_table}' in {elapsed:.2f}s")
        return len(df)

    def load_all(self) -> None:
        """Load all 4 cleaned datasets into PostgreSQL."""
        if not self.check_connection():
            print("\nError: Could not connect to PostgreSQL. Is Docker running? (docker compose up -d postgres-warehouse)")
            sys.exit(1)

        print("\n" + "=" * 75)
        print("STARTING DATA WAREHOUSE INGESTION")
        print(f"Target: {self.host}:{self.port}/{self.database}")
        print("=" * 75)

        self.init_tables()

        self.load_table("quant_daily_features.csv", "quant_daily_features", "trade_date")
        self.load_table("cleaned_market_prices.csv", "market_prices", "symbol, trade_date")
        self.load_table("cleaned_macro_indicators.csv", "macro_indicators", "series_id, obs_date")
        self.load_table("cleaned_cot_positioning.csv", "cot_positioning", "commodity, report_date")

        print("\n" + "=" * 75)
        print("DATA WAREHOUSE INGESTION COMPLETED SUCCESSFULLY!")
        print("Data Scientists can now connect via:")
        print(f"  Host: {self.host} | Port: {self.port} | Database: {self.database} | User: {self.user}")
        print("=" * 75 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="PostgreSQL Data Warehouse Loader")
    parser.add_argument("--check-connection", action="store_true", help="Check connection to warehouse")
    parser.add_argument("--init-tables", action="store_true", help="Initialize warehouse tables & indexes")
    parser.add_argument("--load-all", action="store_true", help="Load all cleaned CSVs into warehouse")
    args = parser.parse_args()

    loader = WarehouseLoader()

    if args.check_connection:
        loader.check_connection()
    elif args.init_tables:
        if loader.check_connection():
            loader.init_tables()
    else:
        loader.load_all()


if __name__ == "__main__":
    main()
