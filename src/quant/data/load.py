import pandas as pd
from tvDatafeed import Interval, TvDatafeed


def load_ohlcv(
    symbol: str = "FEDFUNDS",
    timeframe: str = "1D",
    exchange: str = "FRED",
    start: str = "2010-01-01",
    end: str = "2026-09-16",
    n_bars: int = 5000,
) -> pd.DataFrame:
    if not 1 <= n_bars <= 5000:
        raise ValueError("n_bars must be between 1 and 5000")

    intervals = {
        "1D": Interval.in_daily,
        "1W": Interval.in_weekly,
        "1M": Interval.in_monthly,
        "1m": Interval.in_1_minute,
    }
    if timeframe not in intervals:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    history = TvDatafeed().get_hist(
        symbol=symbol,
        exchange=exchange,
        interval=intervals[timeframe],
        n_bars=n_bars,
    )
    if history is None or history.empty:
        raise ValueError(f"No TradingView history found for {exchange}:{symbol}")

    history.index = pd.to_datetime(history.index)
    if start and end:
        return history.loc[start:end]
    return history
