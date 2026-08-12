"""Relative Strength Index (Wilder's smoothing)."""

from __future__ import annotations

from typing import overload

import numpy as np
import pandas as pd

from engine.config import RSIParams
from engine.indicators.base import resolve_source, wilder_smooth_vectorized


def min_bars_required(params: RSIParams) -> int:
    """RSI first valid at index period (TA-Lib)."""
    return params.period + 1


def _rsi_from_source(source: pd.Series, period: int) -> pd.Series:
    delta = source.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = wilder_smooth_vectorized(gain, period)
    avg_loss = wilder_smooth_vectorized(loss, period)

    rs = avg_gain / avg_loss
    rsi_values = 100.0 - (100.0 / (1.0 + rs))

    # Constant price: both averages zero -> NaN
    both_zero = (avg_gain == 0) & (avg_loss == 0)
    rsi_values = rsi_values.where(~both_zero, np.nan)

    # avg_loss == 0, avg_gain > 0 -> 100
    rsi_values = rsi_values.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)

    # avg_gain == 0, avg_loss > 0 -> 0
    rsi_values = rsi_values.where(~((avg_gain == 0) & (avg_loss > 0)), 0.0)

    return rsi_values


@overload
def rsi(df: pd.DataFrame, params: RSIParams) -> pd.Series: ...


@overload
def rsi(series: pd.Series, period: int) -> pd.Series: ...


def rsi(
    df_or_series: pd.DataFrame | pd.Series,
    params_or_period: RSIParams | int,
) -> pd.Series:
    """
    RSI with Wilder's smoothing.

    Call styles:
    - ``rsi(df, RSIParams(...))`` — legacy DataFrame API (source from params).
    - ``rsi(series, period)`` — Series facade for class-based strategies.

    Constant price policy:
    - avg_gain == 0 and avg_loss == 0 -> NaN
    - avg_loss == 0 and avg_gain > 0 -> 100.0
    - avg_gain == 0 and avg_loss > 0 -> 0.0
    """
    if isinstance(params_or_period, RSIParams):
        if not isinstance(df_or_series, pd.DataFrame):
            raise TypeError("rsi(df, RSIParams) requires a DataFrame as the first argument")
        source = resolve_source(df_or_series, params_or_period.source)
        return _rsi_from_source(source, params_or_period.period)

    if not isinstance(df_or_series, pd.Series):
        raise TypeError("rsi(series, period) requires a Series as the first argument")
    period = int(params_or_period)
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    return _rsi_from_source(df_or_series.astype(float), period)
