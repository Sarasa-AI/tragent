"""Typed configuration for indicators and signal primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

SourceColumn = Literal["open", "high", "low", "close"]
MAType = Literal["sma", "ema"]
InitialRegime = Literal["TREND", "MEAN_REVERSION"]

_ALLOWED_INITIAL_REGIMES: frozenset[str] = frozenset({"TREND", "MEAN_REVERSION"})


def _validate_period(period: int, name: str = "period") -> None:
    if period < 1:
        raise ValueError(f"{name} must be >= 1, got {period}")


@dataclass(frozen=True)
class SMAParams:
    period: int = 20
    source: SourceColumn = "close"

    def __post_init__(self) -> None:
        _validate_period(self.period)


@dataclass(frozen=True)
class EMAParams:
    period: int = 20
    source: SourceColumn = "close"

    def __post_init__(self) -> None:
        _validate_period(self.period)


@dataclass(frozen=True)
class WMAParams:
    period: int = 20
    source: SourceColumn = "close"

    def __post_init__(self) -> None:
        _validate_period(self.period)


@dataclass(frozen=True)
class RSIParams:
    period: int = 14
    source: SourceColumn = "close"

    def __post_init__(self) -> None:
        _validate_period(self.period)


@dataclass(frozen=True)
class ATRParams:
    period: int = 14

    def __post_init__(self) -> None:
        _validate_period(self.period)


@dataclass(frozen=True)
class BollingerParams:
    period: int = 20
    std_mult: float = 2.0
    source: SourceColumn = "close"

    def __post_init__(self) -> None:
        _validate_period(self.period)
        if self.std_mult <= 0:
            raise ValueError(f"std_mult must be > 0, got {self.std_mult}")


@dataclass(frozen=True)
class ADXParams:
    period: int = 14

    def __post_init__(self) -> None:
        _validate_period(self.period)


@dataclass(frozen=True)
class TrendFilterParams:
    adx_period: int = 14
    adx_threshold: float = 25.0

    def __post_init__(self) -> None:
        _validate_period(self.adx_period, "adx_period")
        if self.adx_threshold < 0:
            raise ValueError(f"adx_threshold must be >= 0, got {self.adx_threshold}")


@dataclass(frozen=True)
class MACrossParams:
    fast_period: int = 10
    slow_period: int = 30
    fast_type: MAType = "ema"
    slow_type: MAType = "ema"

    def __post_init__(self) -> None:
        _validate_period(self.fast_period, "fast_period")
        _validate_period(self.slow_period, "slow_period")
        if self.fast_period >= self.slow_period:
            raise ValueError(
                f"fast_period ({self.fast_period}) must be < slow_period ({self.slow_period})"
            )


@dataclass(frozen=True)
class MeanReversionParams:
    rsi_period: int = 14
    bb_period: int = 20
    bb_std_mult: float = 2.0
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    source: SourceColumn = "close"

    def __post_init__(self) -> None:
        _validate_period(self.rsi_period, "rsi_period")
        _validate_period(self.bb_period, "bb_period")
        if self.rsi_oversold >= self.rsi_overbought:
            raise ValueError("rsi_oversold must be < rsi_overbought")


@dataclass(frozen=True)
class VolatilityGateParams:
    atr_period: int = 14
    percentile_lookback: int = 252
    low_pct: float = 10.0
    high_pct: float = 90.0

    def __post_init__(self) -> None:
        _validate_period(self.atr_period, "atr_period")
        _validate_period(self.percentile_lookback, "percentile_lookback")
        if self.low_pct >= self.high_pct:
            raise ValueError("low_pct must be < high_pct")


@dataclass(frozen=True)
class RegimeParams:
    adx_period: int = 14
    trend_threshold: float = 25.0
    mean_reversion_threshold: float = 20.0
    initial_regime: InitialRegime = "MEAN_REVERSION"

    def __post_init__(self) -> None:
        _validate_period(self.adx_period, "adx_period")
        if self.trend_threshold < 0:
            raise ValueError(f"trend_threshold must be >= 0, got {self.trend_threshold}")
        if self.mean_reversion_threshold < 0:
            raise ValueError(
                f"mean_reversion_threshold must be >= 0, got {self.mean_reversion_threshold}"
            )
        if self.mean_reversion_threshold > self.trend_threshold:
            raise ValueError(
                f"mean_reversion_threshold ({self.mean_reversion_threshold}) must be "
                f"<= trend_threshold ({self.trend_threshold})"
            )
        if self.initial_regime not in _ALLOWED_INITIAL_REGIMES:
            raise ValueError(
                f"initial_regime must be one of {sorted(_ALLOWED_INITIAL_REGIMES)}, "
                f"got {self.initial_regime!r}"
            )


@dataclass(frozen=True)
class StrategyConfig:
    regime: RegimeParams = field(default_factory=RegimeParams)
    trend_filter: TrendFilterParams = field(default_factory=TrendFilterParams)
    ma_cross: MACrossParams = field(default_factory=MACrossParams)
    mean_reversion: MeanReversionParams = field(default_factory=MeanReversionParams)
    volatility_gate: VolatilityGateParams = field(default_factory=VolatilityGateParams)


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 10000.0
    fee_rate: float = 0.0006
    slippage: float = 0.0002
    position_size_pct: float = 1.0
    execution_price: str = "next_open"

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError(f"initial_capital must be > 0, got {self.initial_capital}")
        if self.fee_rate < 0:
            raise ValueError(f"fee_rate must be >= 0, got {self.fee_rate}")
        if self.slippage < 0:
            raise ValueError(f"slippage must be >= 0, got {self.slippage}")
        if not 0.0 < self.position_size_pct <= 1.0:
            raise ValueError(
                f"position_size_pct must be in (0, 1], got {self.position_size_pct}"
            )
        if self.execution_price != "next_open":
            raise ValueError(
                f"execution_price must be 'next_open', got {self.execution_price!r}"
            )
