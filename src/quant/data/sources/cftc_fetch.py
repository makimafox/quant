"""CFTC Commitments of Traders (COT) data fetcher — connector + CLI.

Fetches weekly COT reports for Gold Futures from CFTC public archive.

Usage as CLI:
    python -m quant.data.sources.cftc_fetch --start-year 2015

Usage as module:
    from quant.data.sources.cftc_fetch import CFTCSource
    source = CFTCSource()
    result = source.fetch_raw("GOLD")
"""

import argparse
from datetime import datetime, timezone
import io
from pathlib import Path
from typing import Optional
import zipfile
import pandas as pd
import requests

from quant.data.sources.base import BaseDataSource, RawDataResult


class CFTCSource(BaseDataSource):
    """Data source connector for CFTC Commitments of Traders (COT) reports."""

    BASE_URL = "https://www.cftc.gov/files/dea/history"
    HEADERS = {"User-Agent": "Mozilla/5.0"}
    GOLD_MARKET = "GOLD - COMMODITY EXCHANGE INC."

    @property
    def source_name(self) -> str:
        return "cftc"

    def fetch_raw(
        self,
        symbol: str = "GOLD",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        period: str = "max",
        interval: str = "1wk",
        start_year: int = 2015,
    ) -> RawDataResult:
        """Fetch raw COT report data for Gold from CFTC.

        Args:
            symbol: Target commodity name (default: 'GOLD').
            start_date: Optional start date 'YYYY-MM-DD'.
            end_date: Optional end date 'YYYY-MM-DD'.
            period: Ignored for CFTC.
            interval: Native weekly frequency.
            start_year: Earliest year to pull annual archives from (default 2015).

        Returns:
            RawDataResult containing DataFrame and metadata.
        """
        now_utc = datetime.now(timezone.utc).isoformat()
        current_year = datetime.now().year
        years = list(range(start_year, current_year + 1))

        dfs = []
        for yr in years:
            url = f"{self.BASE_URL}/deacot{yr}.zip"
            try:
                resp = requests.get(url, headers=self.HEADERS, timeout=20)
                if resp.status_code != 200:
                    print(
                        f"[{self.source_name}] Year {yr} returned status {resp.status_code}"
                    )
                    continue
                z = zipfile.ZipFile(io.BytesIO(resp.content))
                first_file = z.namelist()[0]
                with z.open(first_file) as f:
                    year_df = pd.read_csv(f, low_memory=False)
                    year_df.columns = [c.strip() for c in year_df.columns]
                    if "Market and Exchange Names" in year_df.columns:
                        market_col = (
                            year_df["Market and Exchange Names"].astype(str).str.strip()
                        )
                        gold_subset = year_df[market_col == self.GOLD_MARKET].copy()
                        if not gold_subset.empty:
                            dfs.append(gold_subset)
            except Exception as e:
                print(f"Warning: Failed to fetch CFTC COT for year {yr}: {e}")

        if not dfs:
            raise ValueError(f"Could not retrieve any CFTC COT data for '{symbol}'.")

        combined = pd.concat(dfs, ignore_index=True)

        # Standardize columns
        rename_map = {
            "As of Date in Form YYYY-MM-DD": "date",
            "Market and Exchange Names": "market_name",
            "Open Interest (All)": "open_interest",
            "Noncommercial Positions-Long (All)": "noncomm_long",
            "Noncommercial Positions-Short (All)": "noncomm_short",
            "Noncommercial Positions-Spreading (All)": "noncomm_spread",
            "Commercial Positions-Long (All)": "comm_long",
            "Commercial Positions-Short (All)": "comm_short",
            "Total Reportable Positions-Long (All)": "reportable_long",
            "Total Reportable Positions-Short (All)": "reportable_short",
            "Nonreportable Positions-Long (All)": "nonreportable_long",
            "Nonreportable Positions-Short (All)": "nonreportable_short",
        }

        # Select available columns
        available = {k: v for k, v in rename_map.items() if k in combined.columns}
        df = combined[list(available.keys())].rename(columns=available)

        # Ensure date format and sort chronologically
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = (
            df.sort_values("date")
            .drop_duplicates(subset=["date"])
            .reset_index(drop=True)
        )

        # Numeric conversions
        num_cols = [c for c in df.columns if c not in ["date", "market_name"]]
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Calculate Net Speculator Position (indicator often used in quant research)
        if "noncomm_long" in df.columns and "noncomm_short" in df.columns:
            df["net_speculative_position"] = df["noncomm_long"] - df["noncomm_short"]

        # Date filtering
        if start_date:
            df = df[df["date"] >= start_date]
        if end_date:
            df = df[df["date"] <= end_date]

        # Metadata
        df["symbol"] = "GOLD_COT"
        df["source"] = self.source_name
        df["ingested_at"] = now_utc

        total_rows = len(df)
        min_date = str(df["date"].min())
        max_date = str(df["date"].max())

        return RawDataResult(
            source_name=self.source_name,
            symbol="GOLD_COT",
            data=df,
            start_date=min_date,
            end_date=max_date,
            total_rows=total_rows,
            fetched_at=now_utc,
        )


# ---------------------------------------------------------------------------
# CLI: python -m quant.data.sources.cftc_fetch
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
    print(
        f"- File Size:      {path.stat().st_size / 1024:.2f} KB"
        if path.exists()
        else ""
    )

    print("\n--- Column Types & Null Counts ---")
    null_info = df.isnull().sum()
    for col in df.columns:
        print(f"  {col:<26} | Type: {str(df[col].dtype):<12} | Nulls: {null_info[col]}")

    display_cols = [
        c
        for c in [
            "date",
            "open_interest",
            "noncomm_long",
            "noncomm_short",
            "net_speculative_position",
        ]
        if c in df.columns
    ]
    print("\n--- First 5 Rows (Head) ---")
    print(df[display_cols].head(5).to_string(index=False))
    print("\n--- Last 5 Rows (Tail) ---")
    print(df[display_cols].tail(5).to_string(index=False))
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch CFTC Gold Commitments of Traders (COT) report data"
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2015,
        help="Starting year for historical archives (default: 2015)",
    )
    args = parser.parse_args()

    from quant.data.pipeline.raw_ingestion import RawIngestionPipeline

    pipeline = RawIngestionPipeline()
    result = pipeline.ingest_symbol(
        symbol="GOLD_COT",
        source=CFTCSource(),
        start_year=args.start_year,
        save_csv=True,
    )

    csv_file = str(pipeline.output_dir / "GOLD_COT_raw.csv")
    _print_summary(result, csv_file)


if __name__ == "__main__":
    main()
