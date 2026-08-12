"""Parquet storage with symbol/timeframe partitioning."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd

from data.schema import STANDARD_COLUMNS, canonical_to_safe_symbol, normalize_ohlcv


class ParquetStore:
    """Save and load OHLCV data in partitioned parquet format."""

    def __init__(self, base_path: Path | str = Path("data/parquet")):
        self.base_path = Path(base_path)

    def _partition_path(self, symbol: str, timeframe: str) -> Path:
        safe = canonical_to_safe_symbol(symbol)
        return self.base_path / f"symbol={safe}" / f"timeframe={timeframe}"

    def save(self, df: pd.DataFrame, symbol: str, timeframe: str) -> Path:
        """
        Persist OHLCV data to parquet.

        Sorts by timestamp, deduplicates, and writes atomically via temp file.
        """
        market_type = df["market_type"].iloc[0] if len(df) else "crypto"
        normalized = normalize_ohlcv(df, symbol, market_type, timeframe)

        partition = self._partition_path(symbol, timeframe)
        partition.mkdir(parents=True, exist_ok=True)

        target = partition / "data.parquet"
        temp = partition / "data.parquet.tmp"

        normalized.to_parquet(temp, index=False, engine="pyarrow")
        temp.rename(target)

        return target

    def load(
        self,
        symbol: str,
        timeframe: str,
        start: date | None = None,
        end: date | None = None,
    ) -> pd.DataFrame:
        """Load OHLCV data, optionally filtered by date range."""
        path = self._partition_path(symbol, timeframe) / "data.parquet"
        if not path.exists():
            return pd.DataFrame(columns=STANDARD_COLUMNS)

        df = pd.read_parquet(path, engine="pyarrow")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        if start is not None:
            start_ts = pd.Timestamp(start, tz="UTC")
            df = df[df["timestamp"] >= start_ts]
        if end is not None:
            end_ts = pd.Timestamp(
                datetime.combine(end, datetime.max.time()), tz="UTC"
            )
            df = df[df["timestamp"] <= end_ts]

        return df[STANDARD_COLUMNS].reset_index(drop=True)
