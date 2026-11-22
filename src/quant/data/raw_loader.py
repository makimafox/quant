"""Raw Data Numeric Loader for Pre-Clean EDA.

Allows Data Scientists to inspect and perform Exploratory Data Analysis (EDA)
directly on raw datasets immediately after ingestion, without needing to run
the full cleaning/pipeline alignment steps first.
"""

from pathlib import Path
from typing import Dict, Optional, Union
import numpy as np
import pandas as pd


RAW_DIR = Path(__file__).resolve().parent / "raw"

# Columns expected to be numeric across different asset types
MARKET_NUMERIC = (
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
)
MACRO_NUMERIC = ("value",)
COT_NUMERIC = (
    "open_interest",
    "noncomm_long",
    "noncomm_short",
    "noncomm_spread",
    "comm_long",
    "comm_short",
    "reportable_long",
    "reportable_short",
    "nonreportable_long",
    "nonreportable_short",
)


def _sanitize_symbol(symbol: str) -> str:
    """Convert ticker symbol to raw CSV filename prefix."""
    return symbol.replace("=", "_").replace("^", "").replace("/", "_").replace(".", "_")


def load_raw_numeric(
    symbol: str,
    raw_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Load a single raw dataset and coerce its numeric columns to float64/int64.

    Args:
        symbol: Asset symbol (e.g. 'XAUUSD', 'XAGUSD', '^GSPC', 'DFII10', 'GOLD_COT').
        raw_dir: Optional path to raw directory. Defaults to src/quant/data/raw.

    Returns:
        pd.DataFrame with parsed dates and numeric types, ready for Pre-Clean EDA.
    """
    directory = Path(raw_dir) if raw_dir else RAW_DIR
    clean_sym = _sanitize_symbol(symbol)
    filepath = directory / f"{clean_sym}_raw.csv"

    if not filepath.exists():
        raise FileNotFoundError(f"Raw data file not found: {filepath}")

    # Read raw data preserving all rows
    df = pd.read_csv(filepath, dtype=str, keep_default_na=False)

    # 1. Parse dates
    date_col = "date" if "date" in df.columns else "timestamp"
    if date_col in df.columns:
        df["date"] = pd.to_datetime(df[date_col], errors="coerce")

    if "timestamp_utc" in df.columns:
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], errors="coerce")

    # 2. Coerce numeric columns (invalid characters or dots become np.nan)
    for col in (*MARKET_NUMERIC, *MACRO_NUMERIC, *COT_NUMERIC):
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].replace(["", ".", "None", "null", "NaN"], np.nan),
                errors="coerce",
            )

    return df


def load_all_raw_numeric(
    raw_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, pd.DataFrame]:
    """Load all raw CSV files in the raw directory as numeric DataFrames."""
    directory = Path(raw_dir) if raw_dir else RAW_DIR
    result = {}
    for p in sorted(directory.glob("*_raw.csv")):
        sym = p.stem.replace("_raw", "")
        result[sym] = load_raw_numeric(sym, raw_dir=directory)
    return result
