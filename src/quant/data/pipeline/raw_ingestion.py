"""Raw data ingestion pipeline.

Orchestrates fetching from yfinance, FRED, and CFTC, saving raw CSV artifacts to src/quant/data/raw/.
Designed for both interactive EDA and automated scheduling (Airflow DAG / cron).

Usage as CLI:
    python -m quant.data.pipeline.raw_ingestion --all
    python -m quant.data.pipeline.raw_ingestion --source yfinance
    python -m quant.data.pipeline.raw_ingestion --source fred
    python -m quant.data.pipeline.raw_ingestion --source cftc
    python -m quant.data.pipeline.raw_ingestion --symbol ^GSPC --source yfinance

Scheduled Production Mode (Airflow / Cron):
    python -m quant.data.pipeline.raw_ingestion --all --strict --max-retries 3
"""

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Union
import pandas as pd

from quant.data.sources.base import BaseDataSource, RawDataResult
from quant.data.sources.yfinance_fetch import YFinanceSource
from quant.data.sources.fred_fetch import FredSource
from quant.data.sources.cftc_fetch import CFTCSource


# Full catalog of all data items tracked in docs/data_sources.md
CATALOG: List[Dict[str, str]] = [
    # --- yfinance (Market & Commodity Prices) ---
    {"symbol": "GC=F", "source": "yfinance", "name": "Gold Price / Futures", "freq": "Daily"},
    {"symbol": "^GSPC", "source": "yfinance", "name": "S&P 500 Index", "freq": "Daily"},
    {"symbol": "ES=F", "source": "yfinance", "name": "S&P 500 Futures", "freq": "Daily"},
    {"symbol": "SI=F", "source": "yfinance", "name": "Silver Futures", "freq": "Daily"},
    {"symbol": "HG=F", "source": "yfinance", "name": "Copper Futures", "freq": "Daily"},
    {"symbol": "CL=F", "source": "yfinance", "name": "WTI Crude Oil Futures", "freq": "Daily"},
    {"symbol": "BZ=F", "source": "yfinance", "name": "Brent Crude Oil Futures", "freq": "Daily"},
    {"symbol": "NG=F", "source": "yfinance", "name": "Natural Gas Futures", "freq": "Daily"},
    {"symbol": "^VIX", "source": "yfinance", "name": "CBOE Volatility Index (VIX)", "freq": "Daily"},
    {"symbol": "DX-Y.NYB", "source": "yfinance", "name": "U.S. Dollar Index", "freq": "Daily"},

    # --- FRED (Macroeconomic, Rates, Yields, Credit Spreads) ---
    {"symbol": "DFF", "source": "fred", "name": "Federal Funds Effective Rate", "freq": "Daily"},
    {"symbol": "DFEDTARU", "source": "fred", "name": "Fed Funds Target Rate Upper", "freq": "Daily"},
    {"symbol": "DFEDTARL", "source": "fred", "name": "Fed Funds Target Rate Lower", "freq": "Daily"},
    {"symbol": "DGS2", "source": "fred", "name": "2-Year Treasury Yield", "freq": "Daily"},
    {"symbol": "DGS10", "source": "fred", "name": "10-Year Treasury Yield", "freq": "Daily"},
    {"symbol": "DFII10", "source": "fred", "name": "10-Year Real Yield (TIPS)", "freq": "Daily"},
    {"symbol": "DGS1MO", "source": "fred", "name": "Treasury 1-Month Yield", "freq": "Daily"},
    {"symbol": "DGS3MO", "source": "fred", "name": "Treasury 3-Month Yield", "freq": "Daily"},
    {"symbol": "DGS6MO", "source": "fred", "name": "Treasury 6-Month Yield", "freq": "Daily"},
    {"symbol": "DGS1", "source": "fred", "name": "Treasury 1-Year Yield", "freq": "Daily"},
    {"symbol": "DGS5", "source": "fred", "name": "Treasury 5-Year Yield", "freq": "Daily"},
    {"symbol": "DGS20", "source": "fred", "name": "Treasury 20-Year Yield", "freq": "Daily"},
    {"symbol": "DGS30", "source": "fred", "name": "Treasury 30-Year Yield", "freq": "Daily"},
    {"symbol": "CPIAUCSL", "source": "fred", "name": "Consumer Price Index (CPI)", "freq": "Monthly"},
    {"symbol": "PCEPI", "source": "fred", "name": "PCE Price Index", "freq": "Monthly"},
    {"symbol": "UNRATE", "source": "fred", "name": "Unemployment Rate", "freq": "Monthly"},
    {"symbol": "M2SL", "source": "fred", "name": "M2 Money Supply", "freq": "Monthly"},
    {"symbol": "STLFSI4", "source": "fred", "name": "Financial Stress Index", "freq": "Weekly"},
    {"symbol": "BAMLC0A0CM", "source": "fred", "name": "US Corporate Bond Spread", "freq": "Daily"},
    {"symbol": "BAMLH0A0HYM2", "source": "fred", "name": "US High-Yield Spread", "freq": "Daily"},
    {"symbol": "BAMLC0A4CBBB", "source": "fred", "name": "US BBB Corp Bond Spread", "freq": "Daily"},

    # --- CFTC (Futures Commitments of Traders) ---
    {"symbol": "GOLD_COT", "source": "cftc", "name": "Gold COT Positioning & Open Interest", "freq": "Weekly"},
]


class RawIngestionPipeline:
    """Pipeline for ingesting raw data from external sources and storing as raw artifacts.

    Features:
        - Atomic file writes (writes to .tmp before replacing) to prevent file corruption.
        - Automatic retries with backoff for resilient scheduled executions.
        - Comprehensive error reporting and exit-code propagation for orchestrators (Airflow).
    """

    def __init__(self, output_dir: Optional[Union[str, Path]] = None):
        if output_dir is None:
            # Default to src/quant/data/raw/ directory
            self.output_dir = Path(__file__).resolve().parents[1] / "raw"
        else:
            self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sources: Dict[str, BaseDataSource] = {
            "yfinance": YFinanceSource(),
            "fred": FredSource(),
            "cftc": CFTCSource(),
        }

    @staticmethod
    def _sanitize_symbol(symbol: str) -> str:
        """Convert ticker symbols with special chars like 'GC=F' or '^GSPC' into safe file names."""
        return symbol.replace("=", "_").replace("^", "").replace("/", "_").replace(".", "_")

    @staticmethod
    def _atomic_save_csv(df: pd.DataFrame, path: Path) -> None:
        """Save DataFrame to CSV atomically to guarantee no corrupted files if aborted."""
        tmp_path = path.with_suffix(".tmp")
        df.to_csv(tmp_path, index=False)
        tmp_path.replace(path)

    def ingest_symbol(
        self,
        symbol: str,
        source: Optional[BaseDataSource] = None,
        period: str = "max",
        interval: str = "1d",
        save_csv: bool = True,
    ) -> RawDataResult:
        """Ingest raw data for a single symbol and save to disk atomically."""
        if source is None:
            source = self.sources.get("yfinance", YFinanceSource())

        print(f"[{source.source_name}] Ingesting raw data for symbol: {symbol} (period={period}, interval={interval})...")
        result = source.fetch_raw(symbol=symbol, period=period, interval=interval)

        safe_name = self._sanitize_symbol(symbol)
        csv_path = self.output_dir / f"{safe_name}_raw.csv"

        if save_csv:
            self._atomic_save_csv(result.data, csv_path)
            print(f"Saved raw CSV to: {csv_path} ({len(result.data):,} rows)")

        return result

    def ingest_catalog(
        self,
        source_filter: Optional[str] = None,
        skip_existing: bool = False,
        max_retries: int = 2,
        retry_delay_seconds: float = 2.0,
    ) -> List[Dict]:
        """Ingest all items matching source filter from the catalog with retries.

        Args:
            source_filter: Filter by source ('yfinance', 'fred', 'cftc'). If None, ingests all.
            skip_existing: If True, skips items whose CSV already exists.
            max_retries: Number of retry attempts on network/API errors.
            retry_delay_seconds: Wait seconds before retry.

        Returns:
            List of result dicts summarizing status for each item.
        """
        targets = CATALOG
        if source_filter:
            targets = [item for item in targets if item["source"].lower() == source_filter.lower()]

        print("\n" + "=" * 75)
        print(f"STARTING INGESTION: {len(targets)} series (filter={source_filter or 'ALL'})")
        print(f"Output directory: {self.output_dir}")
        print("=" * 75)

        results = []
        for i, item in enumerate(targets, 1):
            symbol = item["symbol"]
            src_name = item["source"]
            desc = item["name"]
            safe_name = self._sanitize_symbol(symbol)
            csv_path = self.output_dir / f"{safe_name}_raw.csv"

            print(f"\n[{i}/{len(targets)}] Fetching {symbol} ({desc}) via {src_name}...")

            if skip_existing and csv_path.exists() and csv_path.stat().st_size > 0:
                print(f"-> Existing file found ({csv_path.name}), skipping.")
                results.append({
                    "symbol": symbol,
                    "name": desc,
                    "source": src_name,
                    "status": "SKIPPED",
                    "rows": 0,
                    "date_range": "cached",
                    "file": str(csv_path.name),
                })
                continue

            source_instance = self.sources.get(src_name)
            if not source_instance:
                print(f"Error: Unknown source '{src_name}'")
                results.append({
                    "symbol": symbol,
                    "name": desc,
                    "source": src_name,
                    "status": "FAILED",
                    "rows": 0,
                    "date_range": "N/A",
                    "file": "-",
                })
                continue

            # Fetch with retry logic
            last_err = None
            success = False
            for attempt in range(1, max_retries + 1):
                start_t = time.time()
                try:
                    raw_res = source_instance.fetch_raw(symbol=symbol)
                    self._atomic_save_csv(raw_res.data, csv_path)
                    elapsed = time.time() - start_t
                    file_size_kb = csv_path.stat().st_size / 1024

                    print(f"-> Success (attempt {attempt}): {raw_res.total_rows:,} rows "
                          f"({raw_res.start_date} to {raw_res.end_date}) [{file_size_kb:.1f} KB in {elapsed:.2f}s]")

                    results.append({
                        "symbol": symbol,
                        "name": desc,
                        "source": src_name,
                        "status": "SUCCESS",
                        "rows": raw_res.total_rows,
                        "date_range": f"{raw_res.start_date} to {raw_res.end_date}",
                        "file": str(csv_path.name),
                    })
                    success = True
                    break
                except Exception as e:
                    last_err = e
                    if attempt < max_retries:
                        print(f"-> Attempt {attempt} failed ({e}), retrying in {retry_delay_seconds}s...")
                        time.sleep(retry_delay_seconds)
                    else:
                        print(f"-> FAILED after {max_retries} attempts for {symbol}: {e}")

            if not success:
                results.append({
                    "symbol": symbol,
                    "name": desc,
                    "source": src_name,
                    "status": f"FAILED ({last_err})",
                    "rows": 0,
                    "date_range": "N/A",
                    "file": "-",
                })

            # Small pause between requests to respect API rate limits
            time.sleep(0.3)

        self._print_batch_summary(results)
        return results

    @staticmethod
    def _print_batch_summary(results: List[Dict]) -> None:
        """Print formatted summary table of batch ingestion results."""
        print("\n" + "=" * 80)
        print("BATCH INGESTION SUMMARY REPORT")
        print("=" * 80)
        header = f"{'Symbol':<14} | {'Source':<10} | {'Status':<10} | {'Rows':<8} | {'Date Range':<24} | {'File':<18}"
        print(header)
        print("-" * len(header))

        success_count = 0
        total_rows = 0

        for r in results:
            stat = "OK" if r["status"] in ["SUCCESS", "SKIPPED"] else "FAIL"
            if stat == "OK":
                success_count += 1
                total_rows += r.get("rows", 0)

            print(f"{r['symbol']:<14} | {r['source']:<10} | {stat:<10} | {r.get('rows', 0):<8,} | {r.get('date_range', 'N/A')[:24]:<24} | {r.get('file', '-'):<18}")

        print("=" * 80)
        print(f"Total Series: {len(results)} | Succeeded: {success_count} | Failed: {len(results) - success_count}")
        print(f"Total Ingested Rows: {total_rows:,}")
        print("=" * 80 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Raw Data Ingestion Pipeline for Quant Research")
    parser.add_argument("--all", action="store_true", help="Ingest all 27+ series from catalog")
    parser.add_argument("--source", type=str, default=None, choices=["yfinance", "fred", "cftc"],
                        help="Ingest all series from a specific source")
    parser.add_argument("--symbol", type=str, default=None,
                        help="Ingest a specific symbol")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip series whose CSV file already exists")
    parser.add_argument("--max-retries", type=int, default=2,
                        help="Max retry attempts for failed downloads (default: 2)")
    parser.add_argument("--strict", action="store_true",
                        help="Exit with code 1 if any series fails (recommended for Airflow / Cron)")
    args = parser.parse_args()

    pipeline = RawIngestionPipeline()

    if args.symbol:
        src = pipeline.sources.get(args.source or "yfinance")
        pipeline.ingest_symbol(symbol=args.symbol, source=src, save_csv=True)
    elif args.all or args.source:
        results = pipeline.ingest_catalog(
            source_filter=args.source,
            skip_existing=args.skip_existing,
            max_retries=args.max_retries,
        )
        failures = sum(1 for r in results if r["status"] not in ["SUCCESS", "SKIPPED"])
        if args.strict and failures > 0:
            print(f"Pipeline finished with {failures} failure(s) in strict mode. Exiting with code 1.")
            sys.exit(1)
    else:
        results = pipeline.ingest_catalog(
            skip_existing=args.skip_existing,
            max_retries=args.max_retries,
        )
        failures = sum(1 for r in results if r["status"] not in ["SUCCESS", "SKIPPED"])
        if args.strict and failures > 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
