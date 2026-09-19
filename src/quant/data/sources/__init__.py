"""Data sources module."""

from quant.data.sources.base import BaseDataSource, RawDataResult
from quant.data.sources.yfinance_fetch import YFinanceSource
from quant.data.sources.fred_fetch import FredSource
from quant.data.sources.cftc_fetch import CFTCSource

__all__ = [
    "BaseDataSource",
    "RawDataResult",
    "YFinanceSource",
    "FredSource",
    "CFTCSource",
]
