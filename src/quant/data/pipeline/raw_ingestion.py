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
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Union
from urllib.error import HTTPError as UrlHTTPError
import pandas as pd
import requests

from quant.data.sources.base import BaseDataSource, RawDataResult
from quant.data.sources.yfinance_fetch import YFinanceSource
from quant.data.sources.tradingview_fetch import TradingViewSource
from quant.data.sources.fred_fetch import FredSource
from quant.data.sources.cftc_fetch import CFTCSource


# Core catalog of key data items for Spot Gold prediction pipeline
CATALOG: List[Dict[str, str]] = [
    # --- TradingView (Spot Precious Metals) ---
    {
        "symbol": "XAUUSD",
        "source": "tradingview",
        "name": "Spot Gold Price (Target)",
        "freq": "Daily",
    },
    {
        "symbol": "XAGUSD",
        "source": "tradingview",
        "name": "Spot Silver Price (Peer)",
        "freq": "Daily",
    },
    # --- yfinance (Market Indices & Currency) ---
    {"symbol": "^GSPC", "source": "yfinance", "name": "S&P 500 Index", "freq": "Daily"},
    {
        "symbol": "^VIX",
        "source": "yfinance",
        "name": "CBOE Volatility Index (VIX)",
        "freq": "Daily",
    },
    {
        "symbol": "DX-Y.NYB",
        "source": "yfinance",
        "name": "U.S. Dollar Index",
        "freq": "Daily",
    },
    # --- FRED (Macroeconomic & Real Yields) ---
    {
        "symbol": "DFII10",
        "source": "fred",
        "name": "10-Year Real Yield (TIPS)",
        "freq": "Daily",
    },
    {
        "symbol": "DGS10",
        "source": "fred",
        "name": "10-Year Treasury Constant Maturity Rate",
        "freq": "Daily",
    },
    {
        "symbol": "DFF",
        "source": "fred",
        "name": "Federal Funds Effective Rate",
        "freq": "Daily",
    },
    {
        "symbol": "DFEDTARU",
        "source": "fred",
        "name": "Federal Funds Target Range Upper Limit",
        "freq": "Daily",
    },
    {
        "symbol": "DFEDTARL",
        "source": "fred",
        "name": "Federal Funds Target Range Lower Limit",
        "freq": "Daily",
    },
    {
        "symbol": "CPIAUCSL",
        "source": "fred",
        "name": "Consumer Price Index (CPI)",
        "freq": "Monthly",
    },
    # --- CFTC (Futures Commitments of Traders) ---
    {
        "symbol": "GOLD_COT",
        "source": "cftc",
        "name": "Gold COT Positioning & Open Interest",
        "freq": "Weekly",
    },
]


def _failure_classification(error: Exception) -> str:
    """Classify known retryable transport failures without exposing error text."""
    error_name = type(error).__name__.lower()
    error_message = str(error).lower()
    if (
        "ratelimit" in error_name
        or "rate limit" in error_message
        or "too many requests" in error_message
    ):
        return "TRANSIENT"
    if isinstance(
        error,
        (TimeoutError, ConnectionError, requests.Timeout, requests.ConnectionError),
    ):
        return "TRANSIENT"

    response = getattr(error, "response", None)
    status = getattr(error, "status_code", None) or getattr(
        response, "status_code", None
    )
    if isinstance(error, UrlHTTPError):
        status = error.code
    if isinstance(status, int):
        if status == 429 or 500 <= status <= 599:
            return "TRANSIENT"
        if 400 <= status <= 499:
            return "PERMANENT"

    if isinstance(error, (ValueError, TypeError, KeyError)):
        return "PERMANENT"
    if isinstance(error, PermissionError):
        return "PERMANENT"
    return "UNKNOWN"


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
            "tradingview": TradingViewSource(),
            "fred": FredSource(),
            "cftc": CFTCSource(),
        }

    @staticmethod
    def _sanitize_symbol(symbol: str) -> str:
        """Convert ticker symbols with special characters into safe file names."""
        return (
            symbol.replace("=", "_")
            .replace("^", "")
            .replace("/", "_")
            .replace(".", "_")
        )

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
        start_year: Optional[int] = None,
        save_csv: bool = True,
    ) -> RawDataResult:
        """Ingest raw data for a single symbol and save to disk atomically."""
        if source is None:
            source = self.sources.get("yfinance", YFinanceSource())

        print(
            f"[{source.source_name}] Ingesting raw data for symbol: {symbol} (period={period}, interval={interval})..."
        )
        fetch_kwargs = {"symbol": symbol, "period": period, "interval": interval}
        if start_year is not None:
            if source.source_name != "cftc":
                raise ValueError("start_year is only supported by the CFTC source")
            fetch_kwargs["start_year"] = start_year
        result = source.fetch_raw(**fetch_kwargs)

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
        cftc_start_year: int = 2015,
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
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        targets = CATALOG
        if source_filter:
            targets = [
                item
                for item in targets
                if item["source"].lower() == source_filter.lower()
            ]

        print("\n" + "=" * 75)
        print(
            f"STARTING INGESTION: {len(targets)} series (filter={source_filter or 'ALL'})"
        )
        print(f"Output directory: {self.output_dir}")
        print("=" * 75)

        results = []
        for i, item in enumerate(targets, 1):
            symbol = item["symbol"]
            src_name = item["source"]
            desc = item["name"]
            safe_name = self._sanitize_symbol(symbol)
            csv_path = self.output_dir / f"{safe_name}_raw.csv"

            print(
                f"\n[{i}/{len(targets)}] Fetching {symbol} ({desc}) via {src_name}..."
            )

            if skip_existing and csv_path.exists() and csv_path.stat().st_size > 0:
                print(f"-> Existing file found ({csv_path.name}), skipping.")
                results.append(
                    {
                        "symbol": symbol,
                        "name": desc,
                        "source": src_name,
                        "status": "SKIPPED",
                        "rows": 0,
                        "date_range": "cached",
                        "file": str(csv_path.name),
                    }
                )
                continue

            source_instance = self.sources.get(src_name)
            if not source_instance:
                print(f"Error: Unknown source '{src_name}'")
                results.append(
                    {
                        "symbol": symbol,
                        "name": desc,
                        "source": src_name,
                        "status": "FAILED",
                        "rows": 0,
                        "date_range": "N/A",
                        "file": "-",
                        "failure_classification": "PERMANENT",
                    }
                )
                continue

            # Fetch with retry logic
            success = False
            for attempt in range(1, max_retries + 1):
                start_t = time.time()
                try:
                    fetch_kwargs = {"symbol": symbol}
                    if src_name == "cftc":
                        fetch_kwargs["start_year"] = cftc_start_year
                    raw_res = source_instance.fetch_raw(**fetch_kwargs)
                    self._atomic_save_csv(raw_res.data, csv_path)
                    elapsed = time.time() - start_t
                    file_size_kb = csv_path.stat().st_size / 1024

                    print(
                        f"-> Success (attempt {attempt}): {raw_res.total_rows:,} rows "
                        f"({raw_res.start_date} to {raw_res.end_date}) [{file_size_kb:.1f} KB in {elapsed:.2f}s]"
                    )

                    results.append(
                        {
                            "symbol": symbol,
                            "name": desc,
                            "source": src_name,
                            "status": "SUCCESS",
                            "rows": raw_res.total_rows,
                            "date_range": f"{raw_res.start_date} to {raw_res.end_date}",
                            "file": str(csv_path.name),
                            "failure_classification": None,
                        }
                    )
                    success = True
                    break
                except Exception as e:
                    failure_classification = _failure_classification(e)
                    if failure_classification == "TRANSIENT" and attempt < max_retries:
                        retry_wait = min(
                            retry_delay_seconds * (2 ** (attempt - 1)), 60.0
                        )
                        print(
                            f"-> TRANSIENT failure on attempt {attempt}; retrying in {retry_wait}s..."
                        )
                        time.sleep(retry_wait)
                    elif failure_classification == "TRANSIENT":
                        print(
                            f"-> TRANSIENT failure after {attempt} attempts for {symbol}."
                        )
                    else:
                        print(
                            f"-> {failure_classification} failure on attempt {attempt} for {symbol}; stopping."
                        )
                        break

            if not success:
                results.append(
                    {
                        "symbol": symbol,
                        "name": desc,
                        "source": src_name,
                        "status": f"FAILED ({failure_classification})",
                        "failure_classification": failure_classification,
                        "rows": 0,
                        "date_range": "N/A",
                        "file": "-",
                    }
                )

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

            print(
                f"{r['symbol']:<14} | {r['source']:<10} | {stat:<10} | {r.get('rows', 0):<8,} | {r.get('date_range', 'N/A')[:24]:<24} | {r.get('file', '-'):<18}"
            )

        print("=" * 80)
        print(
            f"Total Series: {len(results)} | Succeeded: {success_count} | Failed: {len(results) - success_count}"
        )
        print(f"Total Ingested Rows: {total_rows:,}")
        print("=" * 80 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Raw Data Ingestion Pipeline for Quant Research"
    )
    parser.add_argument(
        "--all", action="store_true", help="Ingest all 12 core sources from catalog"
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        choices=["yfinance", "tradingview", "fred", "cftc"],
        help="Ingest all series from a specific source",
    )
    parser.add_argument(
        "--symbol", type=str, default=None, help="Ingest a specific symbol"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip series whose CSV file already exists",
    )
    parser.add_argument(
        "--cot-start-year",
        type=int,
        default=2015,
        help="Earliest CFTC archive year for GOLD_COT (default: 2015)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max retry attempts for failed downloads (default: 2)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any series fails (recommended for Airflow / Cron)",
    )
    args = parser.parse_args()

    pipeline = RawIngestionPipeline()

    if args.symbol:
        src = pipeline.sources.get(args.source or "yfinance")
        start_year = (
            args.cot_start_year
            if (args.source or "yfinance").lower() == "cftc"
            else None
        )
        pipeline.ingest_symbol(
            symbol=args.symbol, source=src, start_year=start_year, save_csv=True
        )
    elif args.all or args.source:
        results = pipeline.ingest_catalog(
            source_filter=args.source,
            skip_existing=args.skip_existing,
            cftc_start_year=args.cot_start_year,
            max_retries=args.max_retries,
        )
        failures = sum(1 for r in results if r["status"] not in ["SUCCESS", "SKIPPED"])
        if args.strict and failures > 0:
            print(
                f"Pipeline finished with {failures} failure(s) in strict mode. Exiting with code 1."
            )
            sys.exit(1)
    else:
        results = pipeline.ingest_catalog(
            skip_existing=args.skip_existing,
            cftc_start_year=args.cot_start_year,
            max_retries=args.max_retries,
        )
        failures = sum(1 for r in results if r["status"] not in ["SUCCESS", "SKIPPED"])
        if args.strict and failures > 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
