"""Read one consistent, read-only snapshot of modeling source tables."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from quant.data.warehouse import get_engine


@dataclass(frozen=True)
class ModelingSnapshot:
    """Source tables read from one PostgreSQL repeatable-read snapshot."""

    market_prices: pd.DataFrame
    macro_indicators: pd.DataFrame
    cot_positioning: pd.DataFrame
    daily_features: pd.DataFrame
    snapshot_id: str


def load_modeling_snapshot(engine: Engine | None = None) -> ModelingSnapshot:
    """Load all feature inputs atomically from the configured warehouse."""
    engine = engine or get_engine()
    queries = {
        "market_prices": "SELECT * FROM market_prices ORDER BY symbol, trade_date",
        "macro_indicators": "SELECT * FROM macro_indicators ORDER BY series_id, obs_date",
        "cot_positioning": "SELECT * FROM cot_positioning ORDER BY commodity, report_date",
        "daily_features": "SELECT * FROM quant_daily_features ORDER BY trade_date",
    }
    with engine.connect() as base_connection:
        connection = base_connection.execution_options(
            isolation_level="REPEATABLE READ"
        )
        transaction = connection.begin()
        try:
            connection.exec_driver_sql("SET TRANSACTION READ ONLY")
            snapshot_id = str(
                connection.execute(
                    text("SELECT txid_current_snapshot()::text")
                ).scalar_one()
            )
            frames = {
                name: pd.read_sql(text(query), connection)
                for name, query in queries.items()
            }
            transaction.commit()
        except Exception:
            transaction.rollback()
            raise

    empty = [name for name, frame in frames.items() if frame.empty]
    if empty:
        raise ValueError(f"warehouse modeling snapshot has empty tables: {empty}")
    return ModelingSnapshot(
        market_prices=frames["market_prices"],
        macro_indicators=frames["macro_indicators"],
        cot_positioning=frames["cot_positioning"],
        daily_features=frames["daily_features"],
        snapshot_id=snapshot_id,
    )
