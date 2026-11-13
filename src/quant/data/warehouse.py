"""PostgreSQL Data Warehouse Client & Access Layer for Data Scientists.

Provides easy, high-level helper functions for Data Scientists to load
datasets from the PostgreSQL Warehouse directly into Pandas DataFrames.

Usage:
    from quant.data.warehouse import load_daily_features, get_engine

    # 1. Load Master Wide Dataset
    df = load_daily_features(start_date="2020-01-01")

    # 2. Load Specific Asset Market Prices
    gold_df = load_market_prices(symbol="XAUUSD")
"""

import os
from pathlib import Path
from typing import List, Optional
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


def _load_env_if_needed() -> None:
    """Load .env file if environment variables are not set."""
    root_dir = Path(__file__).resolve().parents[3]  # src/quant/data -> root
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


_cached_engine: Optional[Engine] = None


def get_engine() -> Engine:
    """Get or create cached SQLAlchemy engine to PostgreSQL Warehouse."""
    global _cached_engine
    if _cached_engine is not None:
        return _cached_engine

    _load_env_if_needed()

    user = os.getenv("WAREHOUSE_USER", "quant")
    password = os.getenv("WAREHOUSE_PASSWORD", "quant_password")
    host = os.getenv("WAREHOUSE_HOST", "127.0.0.1")
    port = int(os.getenv("WAREHOUSE_PORT", "5433"))
    database = os.getenv("WAREHOUSE_DB", "quant_warehouse")

    conn_str = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"
    _cached_engine = create_engine(
        conn_str,
        connect_args={"connect_timeout": 5},
        pool_pre_ping=True,
    )
    return _cached_engine


def commit_snapshot_transaction(connection) -> None:
    """Commit an explicitly opened snapshot transaction across SQLAlchemy 1.4/2.x.

    SQLAlchemy 2 connections expose ``Connection.commit`` by default. The
    legacy 1.4 API used by the Airflow image does not; issue COMMIT through its
    driver SQL interface in that case.
    """
    commit = getattr(connection, "commit", None)
    if callable(commit):
        commit()
    else:
        connection.exec_driver_sql("COMMIT")


def test_connection() -> bool:
    """Test connection to PostgreSQL Warehouse."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text("SELECT version();")).fetchone()
            print(f"[Warehouse] Connected successfully: {result[0][:40]}...")
            return True
    except Exception as e:
        print(f"[Warehouse] Connection failed: {e}")
        return False


def query_postgres(
    query: str,
    params: Optional[dict] = None,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """Run a parameterized SQL query and return its rows as a DataFrame.

    Args:
        query: SQL statement, using SQLAlchemy-style named binds (for example,
            ``SELECT * FROM market_prices WHERE symbol = :symbol``).
        params: Optional values for the named bind parameters.
        engine: Optional SQLAlchemy engine. Defaults to the configured
            PostgreSQL warehouse engine.

    Returns:
        The query result as a pandas DataFrame.
    """
    return pd.read_sql(text(query), engine or get_engine(), params=params)


def load_daily_features(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load exploratory wide features (not point-in-time verified).

    Args:
        start_date: Start trade date filter (inclusive, e.g. "2020-01-01").
        end_date: End trade date filter (inclusive, e.g. "2026-09-18").
        columns: List of specific column names to load. If None, loads all columns.

    Returns:
        pd.DataFrame sorted chronologically by trade_date.
    """
    engine = get_engine()
    cols_sql = ", ".join(columns) if columns else "*"
    query = f"SELECT {cols_sql} FROM quant_daily_features WHERE 1=1"

    params = {}
    if start_date:
        query += " AND trade_date >= :start_date"
        params["start_date"] = start_date
    if end_date:
        query += " AND trade_date <= :end_date"
        params["end_date"] = end_date

    query += " ORDER BY trade_date ASC;"
    return pd.read_sql(text(query), engine, params=params)


def load_market_prices(
    symbol: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Load Granular Market OHLCV prices (market_prices).

    Args:
        symbol: Asset symbol (e.g. "XAUUSD", "XAGUSD", "^GSPC"). If None, loads all symbols.
        start_date: Start trade date filter (inclusive, e.g. "2020-01-01").
        end_date: End trade date filter (inclusive, e.g. "2026-09-18").

    Returns:
        pd.DataFrame sorted by symbol, trade_date.
    """
    engine = get_engine()
    query = "SELECT * FROM market_prices WHERE 1=1"
    params = {}

    if symbol:
        query += " AND symbol = :symbol"
        params["symbol"] = symbol
    if start_date:
        query += " AND trade_date >= :start_date"
        params["start_date"] = start_date
    if end_date:
        query += " AND trade_date <= :end_date"
        params["end_date"] = end_date

    query += " ORDER BY symbol, trade_date ASC;"
    return pd.read_sql(text(query), engine, params=params)


def load_macro_indicators(
    series_id: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Load FRED Macroeconomic time series (macro_indicators).

    Args:
        series_id: FRED series ID (e.g. "DGS10", "DFF", "CPIAUCSL"). If None, loads all.
        start_date: Start date filter (inclusive).
        end_date: End date filter (inclusive).

    Returns:
        pd.DataFrame sorted by series_id, obs_date.
    """
    engine = get_engine()
    query = "SELECT * FROM macro_indicators WHERE 1=1"
    params = {}

    if series_id:
        query += " AND series_id = :series_id"
        params["series_id"] = series_id
    if start_date:
        query += " AND obs_date >= :start_date"
        params["start_date"] = start_date
    if end_date:
        query += " AND obs_date <= :end_date"
        params["end_date"] = end_date

    query += " ORDER BY series_id, obs_date ASC;"
    return pd.read_sql(text(query), engine, params=params)


def load_cot_positioning(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Load CFTC Commitments of Traders Gold reports (cot_positioning).

    Args:
        start_date: Start report date filter (inclusive).
        end_date: End report date filter (inclusive).

    Returns:
        pd.DataFrame sorted by report_date.
    """
    engine = get_engine()
    query = "SELECT * FROM cot_positioning WHERE 1=1"
    params = {}

    if start_date:
        query += " AND report_date >= :start_date"
        params["start_date"] = start_date
    if end_date:
        query += " AND report_date <= :end_date"
        params["end_date"] = end_date

    query += " ORDER BY report_date ASC;"
    return pd.read_sql(text(query), engine, params=params)
