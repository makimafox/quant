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
import os
from pathlib import Path
from typing import Optional
import pandas as pd
import requests

from quant.data.sources.base import BaseDataSource, RawDataResult


class FredSource(BaseDataSource):
    """Data source connector for Federal Reserve Economic Data (FRED)."""

    BASE_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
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
            raise ConnectionError(
                f"Failed to fetch FRED series '{clean_symbol}': {e}"
            ) from e

        # Check if response is an error HTML page instead of CSV
        if (
            resp.text.strip().startswith("<!DOCTYPE")
            or "error" in resp.text[:100].lower()
        ):
            raise ValueError(
                f"FRED returned invalid response or series '{clean_symbol}' not found."
            )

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
            raise ValueError(
                f"No data after filtering for series '{clean_symbol}' ({start_date} to {end_date})."
            )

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

    def fetch_vintage_snapshots(
        self,
        symbol: str,
        vintage_dates: list[str],
        *,
        api_key: str | None = None,
        observation_start: str | None = None,
        observation_end: str | None = None,
    ) -> RawDataResult:
        """Fetch date-level FRED snapshots while preserving revision metadata.

        Vintage dates are snapshot dates, not intraday publication timestamps.
        This method deliberately does not synthesize ``published_at`` or
        ``available_at``; callers need independent timing evidence for PIT use.
        """
        clean_symbol = symbol.strip().upper()
        if not clean_symbol:
            raise ValueError("symbol must be non-empty")
        if not vintage_dates:
            raise ValueError("at least one vintage date is required")
        normalized_dates = []
        for vintage_date in vintage_dates:
            try:
                parsed_date = datetime.strptime(vintage_date, "%Y-%m-%d").date()
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid vintage date: {vintage_date!r}; expected YYYY-MM-DD"
                ) from exc
            if parsed_date.isoformat() != vintage_date:
                raise ValueError(
                    f"invalid vintage date: {vintage_date!r}; expected YYYY-MM-DD"
                )
            normalized_dates.append(vintage_date)
        if len(set(normalized_dates)) != len(normalized_dates):
            raise ValueError("vintage dates must be distinct")
        key = api_key or os.getenv("FRED_API_KEY")
        if not key:
            raise ValueError(
                "FRED vintage snapshots require a registered API key via api_key or FRED_API_KEY"
            )

        fetched_at = datetime.now(timezone.utc).isoformat()
        rows: list[dict[str, str]] = []
        for vintage_date in normalized_dates:
            offset = 0
            total_count: int | None = None
            while total_count is None or offset < total_count:
                params = {
                    "series_id": clean_symbol,
                    "api_key": key,
                    "file_type": "json",
                    "output_type": 1,
                    "realtime_start": vintage_date,
                    "realtime_end": vintage_date,
                    "limit": 100000,
                    "offset": offset,
                    "sort_order": "asc",
                }
                if observation_start:
                    params["observation_start"] = observation_start
                if observation_end:
                    params["observation_end"] = observation_end
                try:
                    response = requests.get(
                        self.OBSERVATIONS_URL,
                        params=params,
                        headers=self.HEADERS,
                        timeout=25,
                    )
                    response.raise_for_status()
                    payload = response.json()
                except requests.RequestException as exc:
                    raise ConnectionError(
                        f"Failed to fetch FRED vintage for '{clean_symbol}' on {vintage_date} ({type(exc).__name__})"
                    ) from exc
                except ValueError as exc:
                    raise ValueError(
                        f"FRED returned invalid JSON for '{clean_symbol}' on {vintage_date}"
                    ) from exc
                observations = (
                    payload.get("observations") if isinstance(payload, dict) else None
                )
                if not isinstance(observations, list):
                    raise ValueError(
                        f"FRED response lacks observations for '{clean_symbol}' on {vintage_date}"
                    )
                if total_count is None:
                    try:
                        total_count = int(payload["count"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(
                            "FRED vintage response lacks a valid observation count"
                        ) from exc
                if not observations and offset < total_count:
                    raise ValueError(
                        "FRED vintage pagination returned no observations before the reported count"
                    )
                for observation in observations:
                    required = {"date", "value", "realtime_start", "realtime_end"}
                    if not isinstance(observation, dict) or not required.issubset(
                        observation
                    ):
                        raise ValueError(
                            "FRED vintage observation is missing date, value, or real-time fields"
                        )
                    rows.append(
                        {
                            "date": observation["date"],
                            "value": observation["value"],
                            "symbol": clean_symbol,
                            "source": self.source_name,
                            "vintage_date": vintage_date,
                            "vintage_id": f"{clean_symbol}:{vintage_date}",
                            "realtime_start": observation["realtime_start"],
                            "realtime_end": observation["realtime_end"],
                            "availability_status": "date_level_vintage_intraday_publication_unknown",
                            "ingested_at": fetched_at,
                        }
                    )
                offset += len(observations)
                if len(observations) == 0:
                    break

        frame = pd.DataFrame(
            rows,
            columns=[
                "date",
                "value",
                "symbol",
                "source",
                "vintage_date",
                "vintage_id",
                "realtime_start",
                "realtime_end",
                "availability_status",
                "ingested_at",
            ],
        )
        frame["value"] = pd.to_numeric(
            frame["value"].replace(".", pd.NA), errors="coerce"
        )
        frame = frame.sort_values(["date", "vintage_date"], kind="stable").reset_index(
            drop=True
        )
        date_values = pd.to_datetime(frame["date"], errors="coerce")
        if date_values.isna().any():
            raise ValueError("FRED vintage response contains invalid observation dates")
        return RawDataResult(
            source_name=self.source_name,
            symbol=clean_symbol,
            data=frame,
            start_date=date_values.min().strftime("%Y-%m-%d") if len(frame) else None,
            end_date=date_values.max().strftime("%Y-%m-%d") if len(frame) else None,
            total_rows=len(frame),
            fetched_at=fetched_at,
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
    print(
        f"- File Size:      {path.stat().st_size / 1024:.2f} KB"
        if path.exists()
        else ""
    )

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
    parser = argparse.ArgumentParser(
        description="Fetch raw economic series via FRED and export to CSV"
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default="DFF",
        help="FRED Series ID (e.g. 'DFF', 'DGS10', 'CPIAUCSL'). Default: DFF",
    )
    parser.add_argument(
        "--start", type=str, default=None, help="Start date 'YYYY-MM-DD'"
    )
    parser.add_argument("--end", type=str, default=None, help="End date 'YYYY-MM-DD'")
    parser.add_argument(
        "--vintage-date",
        nargs="+",
        default=None,
        help="Opt-in vintage snapshot dates (requires FRED_API_KEY; output keeps date-level vintage fields and does not infer availability time)",
    )
    parser.add_argument(
        "--vintage-output",
        type=Path,
        default=None,
        help="Output CSV for vintage snapshots; defaults to <raw-dir>/<symbol>_vintages.csv",
    )
    args = parser.parse_args()

    from quant.data.pipeline.raw_ingestion import RawIngestionPipeline

    pipeline = RawIngestionPipeline()
    if args.vintage_date:
        result = FredSource().fetch_vintage_snapshots(args.symbol, args.vintage_date)
        output_path = (
            args.vintage_output or pipeline.output_dir / f"{args.symbol}_vintages.csv"
        )
        pipeline._atomic_save_csv(result.data, output_path)
        _print_summary(result, str(output_path))
        return

    result = pipeline.ingest_symbol(
        symbol=args.symbol,
        source=FredSource(),
        save_csv=True,
    )

    csv_file = str(pipeline.output_dir / f"{args.symbol}_raw.csv")
    _print_summary(result, csv_file)


if __name__ == "__main__":
    main()
