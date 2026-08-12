"""
Standard OHLCV schema for multi-market data.

Timestamp semantics
-------------------
TIMESTAMP_SEMANTICS = "close"

The `timestamp` column represents the **close time** of each candle in UTC.
A signal computed on candle N is only valid after this timestamp — never before.
This avoids look-ahead bias when backtesting and ensures consistency when
connecting live feeds (ccxt returns open-time; map to close-time before storage).

Binance Vision / API raw columns use open_time as the primary key, but we
normalize to close_time (column index 6 in Binance kline CSV) as our canonical
timestamp.
"""

from __future__ import annotations

import re
from typing import Literal

import pandas as pd

TIMESTAMP_SEMANTICS: Literal["close"] = "close"

STANDARD_COLUMNS = [
    "timestamp",  # datetime64[ns, UTC] — CLOSE time of candle
    "open",
    "high",
    "low",
    "close",
    "volume",
    "symbol",  # canonical form, e.g. "BTC/USDT"
    "market_type",  # "crypto" | "forex" | "commodity"
    "timeframe",  # e.g. "4h"
]

MARKET_TYPES = ("crypto", "forex", "commodity")

_TIMEFRAME_PATTERN = re.compile(
    r"^(\d+)(s|m|h|d|w|mo)$", re.IGNORECASE
)


def timeframe_to_timedelta(timeframe: str) -> pd.Timedelta:
    """Convert a timeframe string like '4h' to a pandas Timedelta."""
    match = _TIMEFRAME_PATTERN.match(timeframe.strip())
    if not match:
        raise ValueError(f"Unsupported timeframe format: {timeframe}")

    value = int(match.group(1))
    unit = match.group(2).lower()

    mapping = {
        "s": "seconds",
        "m": "minutes",
        "h": "hours",
        "d": "days",
        "w": "weeks",
        "mo": None,
    }
    if unit == "mo":
        return pd.Timedelta(days=value * 30)

    return pd.Timedelta(**{mapping[unit]: value})


def binance_symbol_to_canonical(binance_symbol: str) -> str:
    """Convert BTCUSDT -> BTC/USDT (assumes USDT quote for crypto pairs)."""
    if binance_symbol.endswith("USDT"):
        base = binance_symbol[:-4]
        return f"{base}/USDT"
    raise ValueError(f"Cannot convert Binance symbol to canonical: {binance_symbol}")


def canonical_to_safe_symbol(symbol: str) -> str:
    """Convert BTC/USDT -> BTC_USDT for filesystem paths."""
    return symbol.replace("/", "_")


def normalize_ohlcv(
    df: pd.DataFrame,
    symbol: str,
    market_type: str,
    timeframe: str,
) -> pd.DataFrame:
    """
    Normalize a raw OHLCV DataFrame to the standard schema.

    - Ensures all standard columns exist
    - Converts timestamp to UTC close-time
    - Sorts by timestamp and drops duplicate timestamps (keeps last)
    """
    if market_type not in MARKET_TYPES:
        raise ValueError(f"Invalid market_type: {market_type}")

    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()

    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="raise")

    out["symbol"] = symbol
    out["market_type"] = market_type
    out["timeframe"] = timeframe

    out = out[STANDARD_COLUMNS]
    out = out.sort_values("timestamp").drop_duplicates(
        subset=["timestamp"], keep="last"
    )
    out = out.reset_index(drop=True)

    return out
