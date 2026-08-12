"""Bounded rolling window for incremental signal computation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from engine.config import (
    ADXParams,
    ATRParams,
    BollingerParams,
    MACrossParams,
    MeanReversionParams,
    RSIParams,
    SMAParams,
    TrendFilterParams,
    VolatilityGateParams,
)
from engine.indicators.adx import min_bars_required as adx_min_bars
from engine.indicators.atr import min_bars_required as atr_min_bars
from engine.indicators.bollinger import min_bars_required as bb_min_bars
from engine.indicators.ma import min_bars_required as ma_min_bars
from engine.indicators.rsi import min_bars_required as rsi_min_bars

WARMUP_MARGIN = 1

SignalPrimitiveParams = (
    TrendFilterParams | MACrossParams | MeanReversionParams | VolatilityGateParams
)


def required_window_size(params: SignalPrimitiveParams) -> int:
    """
    Derive minimum rolling window from indicator dependencies.

    For most primitives: indicator min_bars (+ cross lookback) + margin.
    For volatility_gate: ATR warm-up + percentile_lookback + margin
    (percentile window must sit entirely on valid ATR values).
    """
    if isinstance(params, TrendFilterParams):
        indicator_bars = adx_min_bars(ADXParams(period=params.adx_period))
        return indicator_bars + WARMUP_MARGIN

    if isinstance(params, MACrossParams):
        slow_bars = ma_min_bars(SMAParams(period=params.slow_period))
        return max(slow_bars, params.slow_period + 1) + WARMUP_MARGIN

    if isinstance(params, MeanReversionParams):
        rsi_bars = rsi_min_bars(RSIParams(period=params.rsi_period))
        bb_bars = bb_min_bars(BollingerParams(period=params.bb_period))
        return max(rsi_bars, bb_bars) + WARMUP_MARGIN

    if isinstance(params, VolatilityGateParams):
        # Need ATR warm-up bars plus a full percentile window of valid ATR values.
        atr_bars = atr_min_bars(ATRParams(period=params.atr_period))
        return atr_bars + params.percentile_lookback + WARMUP_MARGIN

    raise TypeError(f"Unknown params type: {type(params)}")


@dataclass
class RollingWindow:
    """Hard-capped FIFO buffer for live incremental computation."""

    max_bars: int
    _df: pd.DataFrame = field(default_factory=pd.DataFrame)

    @classmethod
    def from_params(cls, params: SignalPrimitiveParams) -> RollingWindow:
        return cls(max_bars=required_window_size(params))

    def append(self, bar: pd.Series | dict[str, Any]) -> pd.DataFrame:
        """Append one closed bar; evict oldest if len > max_bars."""
        row = pd.DataFrame([bar])
        if self._df.empty:
            self._df = row.reset_index(drop=True)
        else:
            self._df = pd.concat([self._df, row], ignore_index=True)

        if len(self._df) > self.max_bars:
            self._df = self._df.tail(self.max_bars).reset_index(drop=True)

        return self._df

    @property
    def df(self) -> pd.DataFrame:
        return self._df


def validate_window_size(
    df: pd.DataFrame,
    params: SignalPrimitiveParams,
    *,
    strict_window: bool = False,
) -> None:
    """Warn or raise if DataFrame exceeds required window size."""
    required = required_window_size(params)
    if len(df) > required:
        msg = (
            f"Window has {len(df)} bars but required_window_size is {required}. "
            "Use RollingWindow to enforce memory cap."
        )
        if strict_window:
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=3)
