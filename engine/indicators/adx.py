"""Average Directional Index (ADX) with +DI/-DI (TA-Lib compatible)."""

from __future__ import annotations

from typing import overload

import numpy as np
import pandas as pd

from engine.config import ADXParams

ADX_COLUMNS = ["adx", "plus_di", "minus_di"]


def min_bars_required(params: ADXParams) -> int:
    """ADX first valid at index 2*period - 1 (TA-Lib lookback)."""
    return 2 * params.period


def _talib_adx_full(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Full TA-Lib ADX/+DI/-DI pipeline in a single pass.

    +DI/-DI first valid at index ``period``; ADX at ``2 * period - 1``.
    """
    n = len(high)
    plus_di = np.full(n, np.nan, dtype=np.float64)
    minus_di = np.full(n, np.nan, dtype=np.float64)
    adx_out = np.full(n, np.nan, dtype=np.float64)

    if n <= period:
        return plus_di, minus_di, adx_out

    inv_period = 1.0 / period
    lookback = 2 * period - 1

    prev_high = high[0]
    prev_low = low[0]
    prev_close = close[0]

    prev_plus_dm = 0.0
    prev_minus_dm = 0.0
    prev_tr = 0.0

    # Initial sum over period-1 bars (indices 1 .. period-1).
    for today in range(1, period):
        temp_high = high[today]
        diff_p = temp_high - prev_high
        prev_high = temp_high

        temp_low = low[today]
        diff_m = prev_low - temp_low
        prev_low = temp_low

        tr = max(prev_high - prev_low, abs(prev_high - prev_close), abs(prev_low - prev_close))
        prev_close = close[today]

        if diff_m > 0.0 and diff_p < diff_m:
            prev_minus_dm += diff_m
        elif diff_p > 0.0 and diff_p > diff_m:
            prev_plus_dm += diff_p
        prev_tr += tr

    sum_dx = 0.0
    prev_adx = 0.0

    # Wilder updates from index ``period`` onward.
    for today in range(period, n):
        temp_high = high[today]
        diff_p = temp_high - prev_high
        prev_high = temp_high

        temp_low = low[today]
        diff_m = prev_low - temp_low
        prev_low = temp_low

        tr = max(prev_high - prev_low, abs(prev_high - prev_close), abs(prev_low - prev_close))
        prev_close = close[today]

        prev_minus_dm -= prev_minus_dm * inv_period
        prev_plus_dm -= prev_plus_dm * inv_period
        if diff_m > 0.0 and diff_p < diff_m:
            prev_minus_dm += diff_m
        elif diff_p > 0.0 and diff_p > diff_m:
            prev_plus_dm += diff_p

        prev_tr = prev_tr - prev_tr * inv_period + tr

        has_dx = False
        dx = 0.0
        if prev_tr != 0.0:
            pdi = 100.0 * prev_plus_dm / prev_tr
            mdi = 100.0 * prev_minus_dm / prev_tr
            plus_di[today] = pdi
            minus_di[today] = mdi
            di_sum = pdi + mdi
            if di_sum != 0.0:
                dx = 100.0 * abs(mdi - pdi) / di_sum
                has_dx = True

        if today < lookback:
            if has_dx:
                sum_dx += dx
        elif today == lookback:
            if has_dx:
                sum_dx += dx
            prev_adx = sum_dx * inv_period
            adx_out[today] = prev_adx
        elif has_dx:
            prev_adx = (prev_adx * (period - 1) + dx) * inv_period
            adx_out[today] = prev_adx

    return plus_di, minus_di, adx_out


def _adx_frame(df: pd.DataFrame, period: int) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=ADX_COLUMNS)

    high = df["high"].to_numpy(dtype=np.float64, copy=False)
    low = df["low"].to_numpy(dtype=np.float64, copy=False)
    close = df["close"].to_numpy(dtype=np.float64, copy=False)

    plus_di_arr, minus_di_arr, adx_vals = _talib_adx_full(high, low, close, period)

    return pd.DataFrame(
        {
            "adx": adx_vals,
            "plus_di": plus_di_arr,
            "minus_di": minus_di_arr,
        },
        index=df.index,
    )


@overload
def adx(df: pd.DataFrame, params: ADXParams) -> pd.DataFrame: ...


@overload
def adx(df: pd.DataFrame, period: int) -> pd.Series: ...


def adx(df: pd.DataFrame, params_or_period: ADXParams | int) -> pd.DataFrame | pd.Series:
    """
    ADX with +DI and -DI (TA-Lib compatible pipeline).

    Call styles:
    - ``adx(df, ADXParams(...))`` — legacy; returns DataFrame with adx/plus_di/minus_di.
    - ``adx(df, period)`` — facade; returns the ADX line Series only.
    """
    if isinstance(params_or_period, ADXParams):
        return _adx_frame(df, params_or_period.period)
    period = int(params_or_period)
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    return _adx_frame(df, period)["adx"]


def plus_di(df: pd.DataFrame, period: int) -> pd.Series:
    """+DI line for the given period."""
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    return _adx_frame(df, period)["plus_di"]


def minus_di(df: pd.DataFrame, period: int) -> pd.Series:
    """-DI line for the given period."""
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    return _adx_frame(df, period)["minus_di"]
