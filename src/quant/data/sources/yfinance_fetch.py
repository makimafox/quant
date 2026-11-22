"""yfinance data fetcher — connector + CLI in one file.

Usage as CLI:
    python -m quant.data.sources.yfinance_fetch --symbol ^GSPC
    python -m quant.data.sources.yfinance_fetch --symbol DX-Y.NYB --period 10y

Usage as module:
    from quant.data.sources.yfinance_fetch import YFinanceSource
    source = YFinanceSource()
    result = source.fetch_raw("^GSPC")
"""

import argparse
from datetime import datetime, timezone
from typing import Optional
import pandas as pd
import yfinance as yf

from quant.data.sources.base import BaseDataSource, RawDataResult


class YFinanceSource(BaseDataSource):
    """Data source connector using yfinance."""

    @property
    def source_name(self) -> str:
        return "yfinance"

    def fetch_raw(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        period: str = "max",
        interval: str = "1d",
    ) -> RawDataResult:
        """Fetch raw OHLCV price series for a symbol using yfinance.

        Args:
            symbol: Ticker symbol (e.g. 'GC=F', '^GSPC').
            start_date: Optional start date string 'YYYY-MM-DD'.
            end_date: Optional end date string 'YYYY-MM-DD'.
            period: Data period (e.g. 'max', '10y', '1y') used if start_date is None.
            interval: Bar interval (e.g. '1d', '1h', '5m').

        Returns:
            RawDataResult containing DataFrame and metadata.
        """
        now_utc = datetime.now(timezone.utc).isoformat()
        ticker = yf.Ticker(symbol)

        if start_date:
            df = ticker.history(
                start=start_date, end=end_date, interval=interval, auto_adjust=False
            )
        else:
            df = ticker.history(period=period, interval=interval, auto_adjust=False)

        if df.empty:
            raise ValueError(f"No data returned for symbol '{symbol}' from yfinance.")

        # Reset index so 'Date' becomes an explicit column
        df = df.reset_index()

        # Standardize column naming for raw layer
        rename_map = {
            "Date": "timestamp",
            "Datetime": "timestamp",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
            "Dividends": "dividends",
            "Stock Splits": "stock_splits",
        }
        df = df.rename(columns=rename_map)

        # Ensure timestamp is ISO string / UTC converted
        if "timestamp" in df.columns:
            # Preserve the provider's returned index label. This timestamp is
            # provenance only; it does not authenticate bar completion.
            df["provider_timestamp_raw"] = df["timestamp"].map(str)
            df["timestamp_utc"] = pd.to_datetime(df["timestamp"], utc=True)
            df["date"] = df["timestamp_utc"].dt.strftime("%Y-%m-%d")

        # Attach tracking metadata columns
        df["symbol"] = symbol
        df["source"] = self.source_name
        df["ingested_at"] = now_utc
        # These are request echoes. Keep them out of the frozen warehouse
        # provider-identity fields until an observed provider identity contract
        # is established for this feed.
        df["requested_symbol"] = symbol
        df["requested_interval"] = interval

        total_rows = len(df)
        min_date = str(df["date"].min()) if "date" in df.columns else None
        max_date = str(df["date"].max()) if "date" in df.columns else None

        return RawDataResult(
            source_name=self.source_name,
            symbol=symbol,
            data=df,
            start_date=min_date,
            end_date=max_date,
            total_rows=total_rows,
            fetched_at=now_utc,
        )


# ---------------------------------------------------------------------------
# CLI: python -m quant.data.sources.yfinance_fetch --symbol GC=F
# ---------------------------------------------------------------------------


def _sanitize_symbol(symbol: str) -> str:
    """Convert ticker symbols with special chars into safe file names."""
    return symbol.replace("=", "_").replace("^", "").replace("/", "_").replace(".", "_")


def _print_summary(result: RawDataResult, csv_path: str) -> None:
    """Print ingestion summary to console."""
    from pathlib import Path

    df = result.data
    path = Path(csv_path)

    print("\n" + "=" * 60)
    print(f"[INGESTION SUMMARY] {result.symbol} ({result.source_name})")
    print("=" * 60)
    print(f"- Total Rows:     {result.total_rows:,}")
    print(f"- Date Range:     {result.start_date} to {result.end_date}")
    print(f"- CSV Saved to:   {path}")
    print(f"- File Size:      {path.stat().st_size / 1024:.2f} KB")

    print("\n--- Column Types & Null Counts ---")
    null_info = df.isnull().sum()
    for col in df.columns:
        print(f"  {col:<16} | Type: {str(df[col].dtype):<12} | Nulls: {null_info[col]}")

    display_cols = [
        c for c in ["date", "open", "high", "low", "close", "volume"] if c in df.columns
    ]
    print("\n--- First 5 Rows (Head) ---")
    print(df[display_cols].head(5).to_string(index=False))
    print("\n--- Last 5 Rows (Tail) ---")
    print(df[display_cols].tail(5).to_string(index=False))
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch raw financial data via yfinance and export to CSV"
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default="^GSPC",
        help="Ticker symbol (e.g. '^GSPC', '^VIX', 'DX-Y.NYB'). Default: ^GSPC",
    )
    parser.add_argument(
        "--period",
        type=str,
        default="max",
        help="Period (e.g. 'max', '10y', '1y'). Default: max",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default="1d",
        help="Interval (e.g. '1d', '1wk'). Default: 1d",
    )
    args = parser.parse_args()

    from quant.data.pipeline.raw_ingestion import RawIngestionPipeline

    pipeline = RawIngestionPipeline()
    result = pipeline.ingest_symbol(
        symbol=args.symbol,
        source=YFinanceSource(),
        period=args.period,
        interval=args.interval,
        save_csv=True,
    )

    safe_name = _sanitize_symbol(args.symbol)
    csv_file = str(pipeline.output_dir / f"{safe_name}_raw.csv")
    _print_summary(result, csv_file)


if __name__ == "__main__":
    main()
