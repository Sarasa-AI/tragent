"""Abstract base class for all data fetchers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import pandas as pd

from data.schema import STANDARD_COLUMNS


class BaseFetcher(ABC):
    """Common interface: fetch(symbol, timeframe, start_date, end_date) -> DataFrame."""

    @abstractmethod
    def fetch(
        self,
        symbol: str,
        timeframe: str,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for the given symbol and date range.

        Returns a DataFrame matching schema.STANDARD_COLUMNS with close-time UTC
        timestamps.
        """

    def _validate_output(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure the output matches the standard schema."""
        missing = set(STANDARD_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"Fetcher output missing columns: {missing}")

        extra = set(df.columns) - set(STANDARD_COLUMNS)
        if extra:
            raise ValueError(f"Fetcher output has unexpected columns: {extra}")

        if df["timestamp"].dt.tz is None:
            raise ValueError("timestamp column must be timezone-aware (UTC)")

        return df[STANDARD_COLUMNS].copy()
