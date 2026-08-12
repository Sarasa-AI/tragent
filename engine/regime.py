"""ADX hysteresis regime detection (batch and incremental)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import pandas as pd

from engine.config import RegimeParams


class MarketRegime(Enum):
    TREND = "TREND"
    MEAN_REVERSION = "MEAN_REVERSION"


def _transition(current: MarketRegime, adx_value: float, params: RegimeParams) -> MarketRegime:
    """Apply one-bar hysteresis rules; NaN keeps previous regime."""
    if pd.isna(adx_value):
        return current
    if adx_value > params.trend_threshold:
        return MarketRegime.TREND
    if adx_value < params.mean_reversion_threshold:
        return MarketRegime.MEAN_REVERSION
    return current


@dataclass
class RegimeState:
    """Mutable regime state for incremental / live processing."""

    params: RegimeParams
    _current: MarketRegime = field(init=False)

    def __post_init__(self) -> None:
        self._current = MarketRegime(self.params.initial_regime)

    @property
    def current(self) -> MarketRegime:
        return self._current

    def update(self, adx_value: float) -> MarketRegime:
        self._current = _transition(self._current, adx_value, self.params)
        return self._current

    def reset(self) -> None:
        self._current = MarketRegime(self.params.initial_regime)


def detect_regime(adx_series: pd.Series, params: RegimeParams) -> pd.Series:
    """
    Batch regime detection with ADX hysteresis.

    - ADX > trend_threshold -> TREND
    - ADX < mean_reversion_threshold -> MEAN_REVERSION
    - Otherwise (inclusive band) or NaN -> keep previous regime
    """
    state = RegimeState(params)
    regimes: list[MarketRegime] = []
    for value in adx_series:
        regimes.append(state.update(float(value) if not pd.isna(value) else float("nan")))
    return pd.Series(regimes, index=adx_series.index, name="regime")
