"""Live CCXT candle feed for forward paper trading (closed bars only)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any, Optional

import ccxt
import pandas as pd

logger = logging.getLogger(__name__)

_OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]

_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)

FALLBACK_ERROR_THRESHOLD = 3


class CcxtCandleFeed:
    """Poll CCXT OHLCV and emit each closed candle once (open-time UTC)."""

    def __init__(
        self,
        exchange_id: str = "binance",
        symbol: str = "BTC/USDT",
        timeframe: str = "1m",
        limit: int = 100,
        exchange_config: Optional[dict[str, Any]] = None,
        now_fn: Callable[[], float] = time.time,
        proxy: str | None = None,
        fallback_exchange_id: str | None = None,
    ) -> None:
        self.exchange_id = exchange_id
        self.symbol = symbol
        self.timeframe = timeframe
        self.limit = limit
        self.now_fn = now_fn
        self.last_processed_ts: Optional[int] = None
        self.fallback_exchange_id = fallback_exchange_id
        self.consecutive_errors = 0

        config: dict[str, Any] = {
            "enableRateLimit": True,
            "timeout": 15000,
            "headers": {"User-Agent": _DEFAULT_USER_AGENT},
        }
        if proxy:
            config["proxies"] = {"http": proxy, "https": proxy}
        if exchange_config:
            config.update(exchange_config)
        self._exchange_config = config
        self.exchange = self._create_exchange(self.exchange_id)

    def _create_exchange(self, exchange_id: str) -> Any:
        try:
            exchange_cls = getattr(ccxt, exchange_id.lower())
        except AttributeError as exc:
            raise ValueError(f"Unsupported CCXT exchange: '{exchange_id}'") from exc
        return exchange_cls(self._exchange_config)

    def _handle_fetch_error(self, exc: Exception) -> None:
        logger.warning("CCXT fetch_ohlcv failed: %s", exc)
        self.consecutive_errors += 1
        if (
            self.consecutive_errors >= FALLBACK_ERROR_THRESHOLD
            and self.fallback_exchange_id is not None
        ):
            primary = self.exchange_id
            fallback = self.fallback_exchange_id
            logger.warning(
                "Primary exchange '%s' failed 3 times. Falling back to '%s'",
                primary,
                fallback,
            )
            self.exchange = self._create_exchange(fallback)
            self.exchange_id = fallback
            self.fallback_exchange_id = None
            self.consecutive_errors = 0

    def poll_next_bar(self) -> Optional[dict[str, Any]]:
        """Fetch OHLCV and return the latest closed bar, or None if none new."""
        try:
            raw_ohlcv = self.exchange.fetch_ohlcv(
                self.symbol, timeframe=self.timeframe, limit=self.limit
            )
        except (ccxt.NetworkError, ccxt.ExchangeError) as exc:
            self._handle_fetch_error(exc)
            return None

        self.consecutive_errors = 0
        if len(raw_ohlcv) < 2:
            return None

        # CCXT returns the forming bar as the last item — ignore it.
        latest_closed = raw_ohlcv[:-1][-1]
        candle_ts = int(latest_closed[0])
        if self.last_processed_ts is not None and candle_ts <= self.last_processed_ts:
            return None

        self.last_processed_ts = candle_ts
        return {
            "timestamp": pd.to_datetime(candle_ts, unit="ms", utc=True),
            "open": float(latest_closed[1]),
            "high": float(latest_closed[2]),
            "low": float(latest_closed[3]),
            "close": float(latest_closed[4]),
            "volume": float(latest_closed[5]),
        }

    def fetch_ohlcv_dataframe(self) -> pd.DataFrame:
        """Return OHLCV as a DataFrame with UTC timestamps; empty on errors."""
        empty = pd.DataFrame(columns=_OHLCV_COLUMNS)
        try:
            raw_ohlcv = self.exchange.fetch_ohlcv(
                self.symbol, timeframe=self.timeframe, limit=self.limit
            )
        except (ccxt.NetworkError, ccxt.ExchangeError) as exc:
            self._handle_fetch_error(exc)
            return empty

        self.consecutive_errors = 0
        if not raw_ohlcv:
            return empty

        df = pd.DataFrame(raw_ohlcv, columns=_OHLCV_COLUMNS)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = df[col].astype(float)
        return df
