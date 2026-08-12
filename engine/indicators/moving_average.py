"""Series-based moving average facades for class-based strategies."""

from __future__ import annotations

import pandas as pd

from engine.config import EMAParams
from engine.indicators import ma as _ma


def ema(series: pd.Series, period: int) -> pd.Series:
    """
    Exponential Moving Average on a price series.

    Delegates to the TA-Lib-compatible SMA-seeded EMA in ``engine.indicators.ma``.
    Warm-up bars (indices ``0 .. period-2``) are ``NaN``.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    df = pd.DataFrame({"close": series.astype(float)})
    return _ma.ema(df, EMAParams(period=period, source="close"))
