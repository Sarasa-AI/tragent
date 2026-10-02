"""Synthetic 15m frames for the ``architectures_15m`` test modules.

Kept out of ``tests/conftest.py`` on purpose. ``conftest.make_ohlcv`` hard-codes
4-hour bar spacing (``hours=4 * i``), so it cannot produce a frame this track can
consume, and widening it would put a 15m concern into a helper the whole 4h suite
depends on. A separate helper keeps the two tracks' test support disjoint in the
same way their production code is disjoint.

Timestamps follow the project-wide **close-time** convention: bar ``i`` closes at
``base + 15m * (i + 1) - 1ms``, so values land on ``:14:59.999``-style stamps,
exactly as the Binance archives deliver them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from architectures_15m import TIMEFRAME

BAR = pd.Timedelta(minutes=15)
BASE = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")


def close_times(n: int, *, base: pd.Timestamp = BASE) -> pd.DatetimeIndex:
    """``n`` consecutive 15m close timestamps starting from ``base``."""
    return pd.DatetimeIndex(
        [base + BAR * (i + 1) - pd.Timedelta(milliseconds=1) for i in range(n)]
    )


def make_15m_ohlcv(
    n: int = 4_000,
    *,
    seed: int = 7,
    start_price: float = 20_000.0,
    symbol: str = "BTC/USDT",
    base: pd.Timestamp = BASE,
    trend: float = 0.0,
    vol: float = 0.0015,
    constant: bool = False,
) -> pd.DataFrame:
    """Generate a valid synthetic 15m frame.

    ``vol`` defaults to 15 bps per bar, which is the right order of magnitude for
    15m crypto bars — using the 4h helper's 2% would produce a frame whose ATR%
    clears the cost hurdle unconditionally and would therefore hide exactly the
    filter these tests exist to exercise.

    ``trend`` is a per-bar drift added to the log return, for tests that need
    breakouts to actually occur.
    """
    rng = np.random.default_rng(seed)

    if constant:
        closes = np.full(n, start_price, dtype=np.float64)
        spread = np.zeros(n, dtype=np.float64)
    else:
        steps = rng.normal(trend, vol, n)
        closes = start_price * np.exp(np.cumsum(steps))
        spread = np.abs(rng.normal(0.0, vol, n)) * closes

    opens = np.empty(n, dtype=np.float64)
    opens[0] = start_price
    opens[1:] = closes[:-1]

    highs = np.maximum(opens, closes) + spread
    lows = np.minimum(opens, closes) - spread
    lows = np.maximum(lows, 1e-8)

    return pd.DataFrame(
        {
            "timestamp": close_times(n, base=base),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": rng.uniform(10.0, 100.0, n) if not constant else np.full(n, 50.0),
            "symbol": symbol,
            "market_type": "crypto",
            "timeframe": TIMEFRAME,
        }
    )


def make_15m_kline_csv(n: int, *, base: pd.Timestamp = BASE, header: bool = False) -> bytes:
    """Bytes of a Binance-format 15m kline CSV, for the archive-parser test.

    ``close_time`` is written as ``open_time + 15m - 1ms`` in **milliseconds**,
    the way the archives do it, so a parser that silently used ``open_time``
    would produce timestamps 15 minutes early and fail the assertion.
    """
    bar_ms = int(BAR.total_seconds() * 1000)
    base_ms = int(base.timestamp() * 1000)
    lines: list[str] = []
    if header:
        lines.append(
            "open_time,open,high,low,close,volume,close_time,quote_volume,"
            "count,taker_buy_volume,taker_buy_quote_volume,ignore"
        )
    for i in range(n):
        open_ms = base_ms + i * bar_ms
        close_ms = open_ms + bar_ms - 1
        price = 20_000.0 + i
        lines.append(
            f"{open_ms},{price:.2f},{price + 5:.2f},{price - 5:.2f},{price + 1:.2f},"
            f"{1.5 + i:.4f},{close_ms},{30_000.0 + i:.2f},{10 + i},"
            f"{0.7:.4f},{14_000.0:.2f},0"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


__all__ = ["BAR", "BASE", "close_times", "make_15m_kline_csv", "make_15m_ohlcv"]
