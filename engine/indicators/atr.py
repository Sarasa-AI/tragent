"""Average True Range (Wilder's smoothing)."""

from __future__ import annotations

from typing import overload

import numpy as np
import pandas as pd

from engine.config import ATRParams
from engine.indicators.base import true_range, wilder_smooth_vectorized


def min_bars_required(params: ATRParams) -> int:
    """ATR first valid at index period (TA-Lib)."""
    return params.period + 1


def _atr_core(df: pd.DataFrame, period: int) -> pd.Series:
    tr = true_range(df["high"], df["low"], df["close"])
    return wilder_smooth_vectorized(tr, period)


@overload
def atr(df: pd.DataFrame, params: ATRParams) -> pd.Series: ...


@overload
def atr(df: pd.DataFrame, period: int) -> pd.Series: ...


def atr(df: pd.DataFrame, params_or_period: ATRParams | int) -> pd.Series:
    """
    Average True Range with Wilder's smoothing.

    Call styles:
    - ``atr(df, ATRParams(...))`` — legacy Params API.
    - ``atr(df, period)`` — period facade for class-based strategies.
    """
    if isinstance(params_or_period, ATRParams):
        return _atr_core(df, params_or_period.period)
    period = int(params_or_period)
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    return _atr_core(df, period)


def atr_normalized(df: pd.DataFrame, params: ATRParams) -> pd.Series:
    """ATR divided by close (NaN where close is 0 or NaN)."""
    atr_values = atr(df, params)
    close = df["close"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = atr_values / close
    normalized = normalized.where(close != 0, np.nan)
    return normalized
