"""Binance Vision historical kline fetcher (no API key required)."""

from __future__ import annotations

import io
import logging
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from data.config import get_symbol_config
from data.fetchers.base_fetcher import BaseFetcher
from data.schema import normalize_ohlcv

logger = logging.getLogger(__name__)

BASE_URL = "https://data.binance.vision/data/spot"

BINANCE_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]


class BinanceVisionFetcher(BaseFetcher):
    """Download historical OHLCV from data.binance.vision ZIP archives."""

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        self.cache_dir = (
            Path(cache_dir) if cache_dir else Path("data/cache/binance_vision")
        )
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def fetch(
        self,
        symbol: str,
        timeframe: str,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        config = get_symbol_config(symbol)
        if config["source"] != "binance_vision":
            raise ValueError(f"Symbol {symbol} is not configured for binance_vision")

        binance_symbol = config["binance_symbol"]
        market_type = config["market_type"]

        frames: list[pd.DataFrame] = []

        first_month = date(start_date.year, start_date.month, 1)
        current_month_start = date(end_date.year, end_date.month, 1)

        # Monthly files for all complete months before the current month
        month_cursor = first_month
        while month_cursor < current_month_start:
            month_str = month_cursor.strftime("%Y-%m")
            url = (
                f"{BASE_URL}/monthly/klines/{binance_symbol}/{timeframe}/"
                f"{binance_symbol}-{timeframe}-{month_str}.zip"
            )
            df = self._download_and_parse(url, binance_symbol, timeframe)
            if df is not None and not df.empty:
                frames.append(df)
            if month_cursor.month == 12:
                month_cursor = date(month_cursor.year + 1, 1, 1)
            else:
                month_cursor = date(month_cursor.year, month_cursor.month + 1, 1)

        # Daily files for the current (possibly partial) month
        daily_start = max(start_date, current_month_start)
        current_day = daily_start
        while current_day <= end_date:
            day_str = current_day.strftime("%Y-%m-%d")
            url = (
                f"{BASE_URL}/daily/klines/{binance_symbol}/{timeframe}/"
                f"{binance_symbol}-{timeframe}-{day_str}.zip"
            )
            df = self._download_and_parse(url, binance_symbol, timeframe)
            if df is not None and not df.empty:
                frames.append(df)
            current_day += timedelta(days=1)

        if not frames:
            return normalize_ohlcv(
                pd.DataFrame(
                    columns=["timestamp", "open", "high", "low", "close", "volume"]
                ),
                symbol,
                market_type,
                timeframe,
            )

        combined = pd.concat(frames, ignore_index=True)
        combined = normalize_ohlcv(combined, symbol, market_type, timeframe)

        # Filter to requested date range (by close-time timestamp)
        start_ts = pd.Timestamp(start_date, tz="UTC")
        end_ts = pd.Timestamp(
            datetime.combine(end_date, datetime.max.time()), tz="UTC"
        )
        combined = combined[
            (combined["timestamp"] >= start_ts) & (combined["timestamp"] <= end_ts)
        ].reset_index(drop=True)

        return self._validate_output(combined)

    def _download_and_parse(
        self, url: str, binance_symbol: str, timeframe: str
    ) -> pd.DataFrame | None:
        content = self._download(url)
        if content is None:
            return None
        return self._parse_zip(content, binance_symbol, timeframe)

    def _download(self, url: str) -> bytes | None:
        cache_path = self.cache_dir / url.split("/")[-1]
        if cache_path.exists():
            return cache_path.read_bytes()

        for attempt in range(self.max_retries):
            try:
                resp = requests.get(url, timeout=60)
                if resp.status_code == 404:
                    logger.debug("Not found (skip): %s", url)
                    return None
                resp.raise_for_status()
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(resp.content)
                return resp.content
            except requests.RequestException as exc:
                logger.warning(
                    "Download attempt %d/%d failed for %s: %s",
                    attempt + 1,
                    self.max_retries,
                    url,
                    exc,
                )
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2**attempt))

        logger.error("Failed to download after retries: %s", url)
        return None

    def _parse_zip(
        self, content: bytes, binance_symbol: str, timeframe: str
    ) -> pd.DataFrame:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as f:
                raw = pd.read_csv(
                    f,
                    header=None,
                    names=BINANCE_KLINE_COLUMNS,
                )

        # Use close_time (ms) as canonical close-time UTC timestamp
        close_ms = raw["close_time"].astype("int64")
        # Binance uses microsecond timestamps in newer data
        if close_ms.max() > 1e15:
            close_ms = close_ms // 1000

        return pd.DataFrame(
            {
                "timestamp": pd.to_datetime(close_ms, unit="ms", utc=True),
                "open": raw["open"].astype(float),
                "high": raw["high"].astype(float),
                "low": raw["low"].astype(float),
                "close": raw["close"].astype(float),
                "volume": raw["volume"].astype(float),
            }
        )
