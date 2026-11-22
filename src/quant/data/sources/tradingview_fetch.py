"""TradingView data fetcher — connector + CLI.

Fetches historical Spot Gold (XAUUSD) or other symbols directly from TradingView.

Usage as CLI:
    python -m quant.data.sources.tradingview_fetch --symbol XAUUSD --exchange OANDA
    python -m quant.data.sources.tradingview_fetch --symbol XAUUSD --n-bars 5000

Usage as module:
    from quant.data.sources.tradingview_fetch import TradingViewSource
    source = TradingViewSource()
    result = source.fetch_raw("XAUUSD")
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from dateutil.tz import tzlocal
from tvDatafeed import Interval, TvDatafeed

from quant.data.sources.base import BaseDataSource, RawDataResult


class TradingViewSource(BaseDataSource):
    """Data source connector for TradingView (Spot Gold & FX/Bullion)."""

    def __init__(self, username: Optional[str] = None, password: Optional[str] = None):
        self.username = username
        self.password = password
        self._tv: Optional[TvDatafeed] = None

    @property
    def source_name(self) -> str:
        return "tradingview"

    def _get_tv(self) -> TvDatafeed:
        if self._tv is None:
            if self.username and self.password:
                self._tv = TvDatafeed(username=self.username, password=self.password)
            else:
                self._tv = TvDatafeed()
        return self._tv

    def fetch_raw(
        self,
        symbol: str = "XAUUSD",
        exchange: str = "OANDA",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        period: str = "max",
        interval: str = "1d",
        n_bars: int = 5000,
    ) -> RawDataResult:
        """Fetch raw Spot Gold (XAUUSD) OHLCV from TradingView.

        Args:
            symbol: Ticker symbol (default: 'XAUUSD').
            exchange: Exchange/Broker feed (default: 'OANDA').
            start_date: Optional filter start date 'YYYY-MM-DD'.
            end_date: Optional filter end date 'YYYY-MM-DD'.
            period: Ignored for TradingView (uses n_bars).
            interval: Bar interval ('1d', '1h', etc.).
            n_bars: Number of historical bars to request (max 5000 for non-login).

        Returns:
            RawDataResult containing DataFrame and metadata.
        """
        now_utc = datetime.now(timezone.utc).isoformat()
        tv = self._get_tv()

        tv_interval = (
            Interval.in_daily if interval in ("1d", "daily") else Interval.in_1_hour
        )
        df = tv.get_hist(
            symbol=symbol, exchange=exchange, interval=tv_interval, n_bars=n_bars
        )

        if df is None or df.empty:
            raise ValueError(
                f"No data returned for symbol '{exchange}:{symbol}' from TradingView."
            )

        df = df.reset_index()

        # Normalize column names
        # TV columns: ['datetime', 'symbol', 'open', 'high', 'low', 'close', 'volume']
        df = df.rename(columns={"datetime": "timestamp"})
        # Keep provider-returned values before normalizing/overwriting local fields.
        # These are provenance observations, not assertions about bar semantics.
        df["provider_timestamp_raw"] = df["timestamp"].map(str)
        df["provider_symbol"] = df["symbol"].map(str) if "symbol" in df.columns else ""
        df["source_exchange"] = exchange
        df["source_interval"] = interval
        provider_times = pd.to_datetime(df["timestamp"], errors="raise")
        if provider_times.dt.tz is None:
            # tvDatafeed reconstructs Unix epochs with datetime.fromtimestamp(),
            # which returns naive values in the process's local timezone.
            # Localize before converting; utc=True would relabel wall time as UTC.
            provider_times = provider_times.dt.tz_localize(
                tzlocal(), ambiguous="raise", nonexistent="raise"
            )
        df["timestamp_utc"] = provider_times.dt.tz_convert("UTC")
        df["date"] = df["timestamp_utc"].dt.strftime("%Y-%m-%d")

        # Spot has no dividends or stock splits; adj_close equals close
        df["adj_close"] = df["close"]
        df["dividends"] = 0.0
        df["stock_splits"] = 0.0

        # Metadata
        df["symbol"] = symbol
        df["source"] = self.source_name
        df["ingested_at"] = now_utc

        # Filter date range if requested
        if start_date:
            df = df[df["date"] >= start_date]
        if end_date:
            df = df[df["date"] <= end_date]

        # Reorder columns matching raw format
        cols = [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "volume",
            "dividends",
            "stock_splits",
            "timestamp_utc",
            "date",
            "symbol",
            "source",
            "ingested_at",
            "provider_timestamp_raw",
            "provider_symbol",
            "source_exchange",
            "source_interval",
        ]
        df = df[cols].sort_values("date").reset_index(drop=True)

        if symbol in ("XAUUSD", "XAGUSD"):
            volume = pd.to_numeric(df["volume"], errors="coerce")
            if (
                df.empty
                or volume.isna().any()
                or not np.isfinite(volume).all()
                or volume.lt(0).any()
                or not volume.gt(0).any()
            ):
                raise ValueError(
                    f"{exchange}:{symbol} returned missing, invalid, or all-zero spot volume; "
                    "raw CSV was not saved"
                )

        total_rows = len(df)
        min_date = str(df["date"].min()) if not df.empty else None
        max_date = str(df["date"].max()) if not df.empty else None

        return RawDataResult(
            source_name=self.source_name,
            symbol=symbol,
            data=df,
            start_date=min_date,
            end_date=max_date,
            total_rows=total_rows,
            fetched_at=now_utc,
        )


def _sanitize_symbol(symbol: str) -> str:
    return (
        symbol.replace("=", "_")
        .replace("^", "")
        .replace("/", "_")
        .replace(".", "_")
        .replace(":", "_")
    )


def _print_summary(result: RawDataResult, csv_path: str) -> None:
    print("\n" + "=" * 60)
    print("TRADINGVIEW INGESTION SUMMARY")
    print("=" * 60)
    print(f"  Source       : {result.source_name}")
    print(f"  Symbol       : {result.symbol}")
    print(f"  Rows fetched : {result.total_rows:,}")
    print(f"  Date range   : {result.start_date} to {result.end_date}")
    print(f"  Saved to     : {csv_path}")
    print("=" * 60 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch raw historical Spot data from TradingView."
    )
    parser.add_argument(
        "--symbol", type=str, default="XAUUSD", help="Ticker symbol (default: XAUUSD)"
    )
    parser.add_argument(
        "--exchange", type=str, default="OANDA", help="Exchange feed (default: OANDA)"
    )
    parser.add_argument(
        "--n-bars",
        type=int,
        default=5000,
        help="Number of bars to fetch (default: 5000)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None, help="Directory to save raw CSV"
    )
    args = parser.parse_args()

    source = TradingViewSource()
    result = source.fetch_raw(
        symbol=args.symbol, exchange=args.exchange, n_bars=args.n_bars
    )

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = Path(__file__).resolve().parents[1] / "raw"

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_symbol(args.symbol)
    csv_path = out_dir / f"{safe_name}_raw.csv"

    # Atomic write
    tmp_path = csv_path.with_suffix(".tmp")
    result.data.to_csv(tmp_path, index=False)
    tmp_path.replace(csv_path)

    _print_summary(result, str(csv_path))


if __name__ == "__main__":
    main()
