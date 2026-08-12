"""Market-regime entry filter: ADX trend + EMA direction + ATR vol percentile."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine.indicators.adx import adx
from engine.indicators.atr import atr
from engine.indicators.moving_average import ema

ATR_VOL_PERIOD = 14


def _atr_percentile_rank(atr_vals: pd.Series, lookback: int) -> pd.Series:
    """
    Percentile rank of current ATR within trailing ``lookback`` bars + current bar.

    Returns values in [0, 1]. NaN when the rolling window contains invalid ATR.
    """
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")
    window = lookback + 1

    def _rank(w: np.ndarray) -> float:
        if np.isnan(w).any():
            return np.nan
        return float((w[:-1] < w[-1]).sum() / len(w))

    return atr_vals.rolling(window, min_periods=window).apply(_rank, raw=True)


@dataclass(frozen=True)
class RegimeComponents:
    """Threshold-independent regime indicators for WFO component caching."""

    adx: pd.Series
    above_ema: pd.Series
    atr_pct_rank: pd.Series


def compute_regime_components(
    df: pd.DataFrame,
    adx_period: int = 14,
    ema_period: int = 200,
    vol_lookback: int = 100,
) -> RegimeComponents:
    """Compute ADX, close>EMA, and ATR percentile rank on the full frame."""
    if adx_period < 1:
        raise ValueError(f"adx_period must be >= 1, got {adx_period}")
    if ema_period < 1:
        raise ValueError(f"ema_period must be >= 1, got {ema_period}")
    if vol_lookback < 1:
        raise ValueError(f"vol_lookback must be >= 1, got {vol_lookback}")

    close = df["close"].astype(float)
    adx_vals = adx(df, adx_period)
    ema_vals = ema(close, ema_period)
    atr_vals = atr(df, ATR_VOL_PERIOD)
    pct_rank = _atr_percentile_rank(atr_vals, vol_lookback)

    return RegimeComponents(
        adx=adx_vals,
        above_ema=close > ema_vals,
        atr_pct_rank=pct_rank,
    )


def apply_regime_thresholds(
    components: RegimeComponents,
    adx_threshold: float = 25,
    vol_percentile_min: float = 0.5,
) -> pd.Series:
    """Apply tunable thresholds to precomputed regime components."""
    mask = (
        (components.adx > adx_threshold)
        & components.above_ema
        & (components.atr_pct_rank >= vol_percentile_min)
    )
    return mask.fillna(False).astype(bool)


def compute_regime_mask(
    df: pd.DataFrame,
    adx_period: int = 14,
    adx_threshold: float = 25,
    ema_period: int = 200,
    vol_lookback: int = 100,
    vol_percentile_min: float = 0.5,
) -> pd.Series:
    """
    Boolean mask: True only when ADX > threshold, close > EMA, and ATR vol rank is sufficient.

    Uses data up to and including each bar only (no lookahead). Warmup / NaN bars are False.
    """
    components = compute_regime_components(
        df,
        adx_period=adx_period,
        ema_period=ema_period,
        vol_lookback=vol_lookback,
    )
    return apply_regime_thresholds(
        components,
        adx_threshold=adx_threshold,
        vol_percentile_min=vol_percentile_min,
    )
