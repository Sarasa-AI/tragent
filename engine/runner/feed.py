"""Live / mock candle feeds emitting closed OHLCV bars (close-time UTC)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from data.schema import STANDARD_COLUMNS, timeframe_to_timedelta


def open_time_to_close_time(open_time: pd.Timestamp, timeframe: str) -> pd.Timestamp:
    """Map ccxt/open-time kline stamp to Phase 1 close-time UTC."""
    ts = pd.Timestamp(open_time)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts + timeframe_to_timedelta(timeframe) - pd.Timedelta(milliseconds=1)


def normalize_bar(
    bar: pd.Series | dict[str, Any],
    *,
    symbol: str,
    timeframe: str,
    market_type: str = "crypto",
) -> dict[str, Any]:
    """Normalize a bar dict/Series to Phase 1 STANDARD_COLUMNS."""
    if isinstance(bar, pd.Series):
        data = bar.to_dict()
    else:
        data = dict(bar)

    ts = pd.Timestamp(data["timestamp"])
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")

    row = {
        "timestamp": ts,
        "open": float(data["open"]),
        "high": float(data["high"]),
        "low": float(data["low"]),
        "close": float(data["close"]),
        "volume": float(data.get("volume", 0.0)),
        "symbol": str(data.get("symbol", symbol)),
        "market_type": str(data.get("market_type", market_type)),
        "timeframe": str(data.get("timeframe", timeframe)),
    }
    # Ensure column order matches schema.
    return {col: row[col] for col in STANDARD_COLUMNS}


@runtime_checkable
class CandleFeed(Protocol):
    """Source of newly closed OHLCV candles."""

    def poll(self) -> list[dict[str, Any]]:
        """Return newly closed bars since last poll (may be empty)."""
        ...

    def close(self) -> None:
        """Release resources (optional no-op)."""
        ...


class MockCandleFeed:
    """Deterministic feed: emits one closed bar per ``poll`` from a sequence."""

    def __init__(
        self,
        bars: Sequence[pd.Series | dict[str, Any]] | pd.DataFrame,
        *,
        symbol: str = "BTC/USDT",
        timeframe: str = "4h",
        market_type: str = "crypto",
        bars_per_poll: int = 1,
    ) -> None:
        if isinstance(bars, pd.DataFrame):
            self._queue: list[dict[str, Any]] = [
                normalize_bar(
                    row,
                    symbol=symbol,
                    timeframe=timeframe,
                    market_type=market_type,
                )
                for _, row in bars.iterrows()
            ]
        else:
            self._queue = [
                normalize_bar(
                    bar,
                    symbol=symbol,
                    timeframe=timeframe,
                    market_type=market_type,
                )
                for bar in bars
            ]
        self._bars_per_poll = max(1, bars_per_poll)
        self._index = 0
        self._last_emitted: pd.Timestamp | None = None

    def poll(self) -> list[dict[str, Any]]:
        if self._index >= len(self._queue):
            return []
        end = min(self._index + self._bars_per_poll, len(self._queue))
        batch = self._queue[self._index : end]
        # Deduplicate by close-time (defensive; Mock feeds should already be unique).
        out: list[dict[str, Any]] = []
        for bar in batch:
            ts = pd.Timestamp(bar["timestamp"])
            if self._last_emitted is not None and ts <= self._last_emitted:
                continue
            out.append(bar)
            self._last_emitted = ts
        self._index = end
        return out

    def close(self) -> None:
        return None

    @property
    def remaining(self) -> int:
        return max(0, len(self._queue) - self._index)


class CcxtCandleFeed:
    """Poll ccxt OHLCV and emit each closed candle once (close-time UTC)."""

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        *,
        exchange_id: str = "binance",
        poll_interval_sec: float = 5.0,
        limit: int = 50,
        market_type: str = "crypto",
        exchange: Any | None = None,
        now_fn: Any | None = None,
    ) -> None:
        self.symbol = symbol
        self.timeframe = timeframe
        self.poll_interval_sec = poll_interval_sec
        self.limit = limit
        self.market_type = market_type
        self._last_emitted: pd.Timestamp | None = None
        self._now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))

        if exchange is not None:
            self._exchange = exchange
        else:
            import ccxt  # local import keeps unit tests free of network deps

            exchange_cls = getattr(ccxt, exchange_id)
            self._exchange = exchange_cls({"enableRateLimit": True})

    def _ohlcv_to_closed_bars(self, ohlcv: Iterable[Sequence[Any]]) -> list[dict[str, Any]]:
        now = pd.Timestamp(self._now_fn())
        if now.tzinfo is None:
            now = now.tz_localize("UTC")
        else:
            now = now.tz_convert("UTC")

        rows: list[dict[str, Any]] = []
        for candle in ohlcv:
            open_ms = int(candle[0])
            open_ts = pd.Timestamp(open_ms, unit="ms", tz="UTC")
            close_ts = open_time_to_close_time(open_ts, self.timeframe)
            # Only emit fully closed bars (now past close time).
            if now < close_ts:
                continue
            if self._last_emitted is not None and close_ts <= self._last_emitted:
                continue
            rows.append(
                normalize_bar(
                    {
                        "timestamp": close_ts,
                        "open": float(candle[1]),
                        "high": float(candle[2]),
                        "low": float(candle[3]),
                        "close": float(candle[4]),
                        "volume": float(candle[5]),
                    },
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    market_type=self.market_type,
                )
            )
        rows.sort(key=lambda r: pd.Timestamp(r["timestamp"]))
        return rows

    def poll(self) -> list[dict[str, Any]]:
        raw = self._exchange.fetch_ohlcv(self.symbol, timeframe=self.timeframe, limit=self.limit)
        closed = self._ohlcv_to_closed_bars(raw)
        if closed:
            self._last_emitted = pd.Timestamp(closed[-1]["timestamp"])
        return closed

    def close(self) -> None:
        close_fn = getattr(self._exchange, "close", None)
        if callable(close_fn):
            close_fn()


def iter_closed_bars(feed: CandleFeed) -> Iterator[dict[str, Any]]:
    """Yield bars from successive polls until the feed returns empty forever.

    Intended for finite mock feeds; live feeds should use an explicit loop with sleep.
    """
    while True:
        batch = feed.poll()
        if not batch:
            break
        yield from batch
