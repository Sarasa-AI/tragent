"""Bollinger Bands."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.config import BollingerParams, SMAParams
from engine.indicators.base import resolve_source
from engine.indicators.ma import sma

BOLLINGER_COLUMNS = ["upper", "middle", "lower", "bandwidth", "pct_b"]


def min_bars_required(params: BollingerParams) -> int:
    return params.period


def bollinger_bands(df: pd.DataFrame, params: BollingerParams) -> pd.DataFrame:
    """
    Bollinger Bands with bandwidth and %B.

    std uses population std (ddof=0) to match TA-Lib.
    pct_b is NaN when bandwidth is zero.
    """
    source = resolve_source(df, params.source)
    middle = sma(df, SMAParams(period=params.period, source=params.source))
    std = source.rolling(window=params.period, min_periods=params.period).std(ddof=0)

    upper = middle + params.std_mult * std
    lower = middle - params.std_mult * std

    with np.errstate(divide="ignore", invalid="ignore"):
        bandwidth = (upper - lower) / middle
        pct_b = (source - lower) / (upper - lower)

    # NaN when bands collapse
    zero_width = (upper - lower) == 0
    pct_b = pct_b.where(~zero_width, np.nan)

    return pd.DataFrame(
        {
            "upper": upper,
            "middle": middle,
            "lower": lower,
            "bandwidth": bandwidth,
            "pct_b": pct_b,
        },
        index=df.index,
    )
