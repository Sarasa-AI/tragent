"""Moving average indicators: SMA, EMA, WMA."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.config import EMAParams, SMAParams, WMAParams
from engine.indicators.base import resolve_source


def min_bars_required(params: SMAParams | EMAParams | WMAParams) -> int:
    """Minimum bars before the indicator produces a valid value."""
    return params.period


def sma(df: pd.DataFrame, params: SMAParams) -> pd.Series:
    """Simple Moving Average."""
    source = resolve_source(df, params.source)
    return source.rolling(window=params.period, min_periods=params.period).mean()


def ema(df: pd.DataFrame, params: EMAParams) -> pd.Series:
    """
    Exponential Moving Average with SMA seed (TA-Lib compatible).

    First valid value at index period-1 uses SMA of first `period` bars as seed.
    """
    source = resolve_source(df, params.source)
    period = params.period
    values = source.to_numpy(dtype=np.float64, copy=False)
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)

    if n < period:
        return pd.Series(out, index=source.index)

    if np.any(np.isnan(values[:period])):
        return _ema_explicit(source, values, period)

    # Fast path for clean series: SMA seed + ewm(span=period).
    if not np.any(np.isnan(values[period:])):
        seed = float(np.mean(values[:period]))
        tail = values[period - 1 :].copy()
        tail[0] = seed
        smoothed = pd.Series(tail).ewm(span=period, adjust=False).mean().to_numpy()
        out[period - 1 :] = smoothed
        return pd.Series(out, index=source.index)

    return _ema_explicit(source, values, period)


def _ema_explicit(source: pd.Series, values: np.ndarray, period: int) -> pd.Series:
    """EMA with explicit loop (handles mid-series NaNs)."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)

    if n < period or np.any(np.isnan(values[:period])):
        return pd.Series(out, index=source.index)

    out[period - 1] = float(np.mean(values[:period]))
    alpha = 2.0 / (period + 1)
    one_minus = 1.0 - alpha
    prev = out[period - 1]

    for i in range(period, n):
        x = values[i]
        if np.isnan(x):
            out[i] = np.nan
            prev = np.nan
        elif np.isnan(prev):
            prev = x
            out[i] = x
        else:
            prev = alpha * x + one_minus * prev
            out[i] = prev

    return pd.Series(out, index=source.index)


def wma(df: pd.DataFrame, params: WMAParams) -> pd.Series:
    """Weighted Moving Average (linear weights 1..period)."""
    source = resolve_source(df, params.source)
    period = params.period
    weights = np.arange(1, period + 1, dtype=np.float64)
    weight_sum = weights.sum()
    values = source.to_numpy(dtype=np.float64, copy=False)
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)

    if n < period:
        return pd.Series(out, index=source.index)

    # Convolution with reversed weights matches rolling weighted mean.
    conv = np.convolve(values, weights[::-1], mode="valid") / weight_sum
    out[period - 1 :] = conv

    # Propagate NaNs: any NaN in a window invalidates that output.
    if np.any(np.isnan(values)):
        nan_mask = np.isnan(values)
        window_nans = np.convolve(nan_mask.astype(np.float64), np.ones(period), mode="valid")
        out[period - 1 :][window_nans > 0] = np.nan

    return pd.Series(out, index=source.index)
