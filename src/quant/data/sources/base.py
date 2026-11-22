"""Base abstractions for data source connectors."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import pandas as pd


@dataclass
class RawDataResult:
    """Holds metadata and raw data fetched from a source."""

    source_name: str
    symbol: str
    data: pd.DataFrame
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    total_rows: int = 0
    fetched_at: Optional[str] = None


class BaseDataSource(ABC):
    """Abstract base class for all market/economic data connectors."""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Name of the data source provider (e.g. 'yfinance', 'fred')."""
        pass

    @abstractmethod
    def fetch_raw(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        period: str = "max",
        interval: str = "1d",
    ) -> RawDataResult:
        """Fetch raw data for a specific symbol."""
        pass
