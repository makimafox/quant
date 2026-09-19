"""FRED data fetcher — connector + CLI in one file.

Fetches economic series directly from St. Louis Fed (FRED) public CSV endpoints.

Usage as CLI:
    python -m quant.data.sources.fred_fetch --symbol DFF
    python -m quant.data.sources.fred_fetch --symbol DGS10

Usage as module:
    from quant.data.sources.fred_fetch import FredSource
    source = FredSource()
    result = source.fetch_raw("DFF")
"""

import argparse
from datetime import datetime, timezone
import io
from pathlib import Path
from typing import Optional
import pandas as pd
import requests

from quant.data.sources.base import BaseDataSource, RawDataResult


class FredSource(BaseDataSource):
    """Data source connector for Federal Reserve Economic Data (FRED)."""

    BASE_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }

    @property
    def source_name(self) -> str:
        return "fred"

    def fetch_raw(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        period: str = "max",
        interval: str = "1d",
    ) -> RawDataResult:
        """Fetch raw economic series from FRED.

        Args:
            symbol: FRED series ID (e.g. 'DFF', 'DGS10', 'CPIAUCSL').
            start_date: Optional start date string 'YYYY-MM-DD'.
            end_date: Optional end date string 'YYYY-MM-DD'.
            period: Ignored for FRED (always pulls full historical series, then filters).
            interval: Bar/observation frequency (defaults to series native frequency).

        Returns:
            RawDataResult containing DataFrame and metadata.
        """
        now_utc = datetime.now(timezone.utc).isoformat()
        clean_symbol = symbol.strip().upper()
        url = f"{self.BASE_URL}?id={clean_symbol}"

        try:
            resp = requests.get(url, headers=self.HEADERS, timeout=25)
            resp.raise_for_status()
        except requests.RequestException as e:
            raise ConnectionError(f"Failed to fetch FRED series '{clean_symbol}': {e}") from e

        # Check if response is an error HTML page instead of CSV
        if resp.text.strip().startswith("<!DOCTYPE") or "error" in resp.text[:100].lower():
            raise ValueError(f"FRED returned invalid response or series '{clean_symbol}' not found.")

        df = pd.read_csv(io.StringIO(resp.text))
        if df.empty or len(df.columns) < 2:
            raise ValueError(f"No data returned for FRED series '{clean_symbol}'.")

        # FRED headers: either ['observation_date', symbol] or ['DATE', symbol]
        date_col = df.columns[0]
        val_col = df.columns[1]

        df = df.rename(columns={date_col: "date", val_col: "value"})

        # FRED represents missing/holiday values as "." -> convert to NaN numeric
        df["value"] = pd.to_numeric(df["value"], errors="coerce")

        # Sort chronologically
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values("date").reset_index(drop=True)

        # Date filtering if requested
        if start_date:
            df = df[df["date"] >= start_date]
        if end_date:
            df = df[df["date"] <= end_date]

        if df.empty:
            raise ValueError(f"No data after filtering for series '{clean_symbol}' ({start_date} to {end_date}).")

        # Metadata columns
        df["symbol"] = clean_symbol
        df["source"] = self.source_name
        df["ingested_at"] = now_utc

        total_rows = len(df)
        min_date = str(df["date"].min())
        max_date = str(df["date"].max())

        return RawDataResult(
            source_name=self.source_name,
            symbol=clean_symbol,
            data=df,
            start_date=min_date,
            end_date=max_date,
            total_rows=total_rows,
            fetched_at=now_utc,
        )


# ---------------------------------------------------------------------------
# CLI: python -m quant.data.sources.fred_fetch --symbol DFF
# ---------------------------------------------------------------------------

def _print_summary(result: RawDataResult, csv_path: str) -> None:
    df = result.data
    path = Path(csv_path)

    print("\n" + "=" * 60)
    print(f"[INGESTION SUMMARY] {result.symbol} ({result.source_name})")
    print("=" * 60)
    print(f"- Total Rows:     {result.total_rows:,}")
    print(f"- Date Range:     {result.start_date} to {result.end_date}")
    print(f"- CSV Saved to:   {path}")
    print(f"- File Size:      {path.stat().st_size / 1024:.2f} KB" if path.exists() else "")

    print("\n--- Column Types & Null Counts ---")
    null_info = df.isnull().sum()
    for col in df.columns:
        print(f"  {col:<16} | Type: {str(df[col].dtype):<12} | Nulls: {null_info[col]}")

    print("\n--- First 5 Rows (Head) ---")
    print(df[["date", "value", "symbol"]].head(5).to_string(index=False))
    print("\n--- Last 5 Rows (Tail) ---")
    print(df[["date", "value", "symbol"]].tail(5).to_string(index=False))
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch raw economic series via FRED and export to CSV")
    parser.add_argument("--symbol", type=str, default="DFF",
                        help="FRED Series ID (e.g. 'DFF', 'DGS10', 'CPIAUCSL'). Default: DFF")
    parser.add_argument("--start", type=str, default=None,
                        help="Start date 'YYYY-MM-DD'")
    parser.add_argument("--end", type=str, default=None,
                        help="End date 'YYYY-MM-DD'")
    args = parser.parse_args()

    from quant.data.pipeline.raw_ingestion import RawIngestionPipeline

    pipeline = RawIngestionPipeline()
    result = pipeline.ingest_symbol(
        symbol=args.symbol,
        source=FredSource(),
        save_csv=True,
    )

    csv_file = str(pipeline.output_dir / f"{args.symbol}_raw.csv")
    _print_summary(result, csv_file)


if __name__ == "__main__":
    main()
