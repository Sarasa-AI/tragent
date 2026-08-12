"""Shared primitives for indicator computation."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

SourceColumn = Literal["open", "high", "low", "close"]

OHLCV_COLUMNS = frozenset({"open", "high", "low", "close", "volume"})


def resolve_source(df: pd.DataFrame, source: SourceColumn) -> pd.Series:
    """Extract a price column from an OHLCV DataFrame."""
    if source not in df.columns:
        raise ValueError(f"Source column '{source}' not found in DataFrame")
    return df[source].astype(float)


def true_range(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """
    True Range with prior-close gap handling.

    First bar uses high - low (TA-Lib compatible). Subsequent bars use
    max(H-L, |H-prev_C|, |L-prev_C|).
    """
    prev_close = close.shift(1)
    hl = high - low
    hc = (high - prev_close).abs()
    lc = (low - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    if len(tr) > 0:
        tr.iloc[0] = hl.iloc[0]
    return tr


def wilder_smooth(
    series: pd.Series,
    period: int,
    *,
    data_start: int = 1,
) -> pd.Series:
    """
    Wilder's smoothing (RMA) matching TA-Lib seed semantics.

    Parameters
    ----------
    data_start:
        First index included in the seed window. Default 1 matches TA-Lib
        ATR/RSI/DM. Use the first valid DX index for ADX smoothing.

    Seed at index ``data_start + period - 1`` with mean of
    ``series[data_start : data_start + period]``.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")

    values = series.to_numpy(dtype=np.float64, copy=False)
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)

    seed_idx = data_start + period - 1
    if n <= seed_idx:
        return pd.Series(out, index=series.index)

    seed_window = values[data_start : data_start + period]
    if len(seed_window) < period or np.any(np.isnan(seed_window)):
        return _wilder_smooth_explicit(series, period, data_start=data_start)

    # Fast path: no NaNs in seed; use ewm when the remainder is also clean.
    # Recurrence rma[i] = rma[i-1] + (x[i]-rma[i-1])/period == ewm(alpha=1/period).
    if not np.any(np.isnan(values[seed_idx + 1 :])):
        seed = float(np.mean(seed_window))
        tail = values[seed_idx:].copy()
        tail[0] = seed
        smoothed = pd.Series(tail).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()
        out[seed_idx:] = smoothed
        return pd.Series(out, index=series.index)

    return _wilder_smooth_explicit(series, period, data_start=data_start)


def _wilder_smooth_explicit(
    series: pd.Series,
    period: int,
    *,
    data_start: int = 1,
) -> pd.Series:
    """Explicit Wilder smooth for NaN-containing inputs."""
    values = series.to_numpy(dtype=np.float64, copy=False)
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)

    seed_idx = data_start + period - 1
    if n <= seed_idx:
        return pd.Series(out, index=series.index)

    seed_window = values[data_start : data_start + period]
    if len(seed_window) < period or np.any(np.isnan(seed_window)):
        return pd.Series(out, index=series.index)

    seed = float(np.mean(seed_window))
    out[seed_idx] = seed
    prev = seed
    inv_period = 1.0 / period

    for i in range(seed_idx + 1, n):
        x = values[i]
        if np.isnan(x):
            out[i] = np.nan
            prev = np.nan
            continue
        if np.isnan(prev):
            prev = x
        else:
            prev = prev + (x - prev) * inv_period
        out[i] = prev

    return pd.Series(out, index=series.index)


wilder_smooth_vectorized = wilder_smooth


def wilder_min_bars(period: int, *, data_start: int = 1) -> int:
    """Bars required before first valid Wilder-smoothed value (TA-Lib)."""
    return data_start + period
