"""Unified strategy APIs for backtests and live execution."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

from engine.config import ADXParams, StrategyConfig
from engine.indicators.adx import adx
from engine.indicators.adx import min_bars_required as adx_min_bars
from engine.regime import MarketRegime, RegimeState, detect_regime
from engine.signals.primitives import (
    ma_cross,
    mean_reversion_trigger,
    trend_filter,
    volatility_gate,
)
from engine.signals.types import Direction, Signal
from engine.signals.window import WARMUP_MARGIN, required_window_size
from engine.strategy.signal_engine import EntrySignal, IndicatorSnapshot, SignalEngine


def strategy_required_window_size(config: StrategyConfig) -> int:
    """Minimum rolling window covering all child primitives and regime ADX."""
    return max(
        required_window_size(config.trend_filter),
        required_window_size(config.ma_cross),
        required_window_size(config.mean_reversion),
        required_window_size(config.volatility_gate),
        adx_min_bars(ADXParams(period=config.regime.adx_period)) + WARMUP_MARGIN,
    )


def _regime_code(regime: MarketRegime) -> float:
    return 1.0 if regime is MarketRegime.TREND else 0.0


def _annotate(signal: Signal, regime: MarketRegime) -> Signal:
    snapshot = dict(signal.indicator_snapshot)
    snapshot["regime"] = _regime_code(regime)
    return Signal(
        timestamp=signal.timestamp,
        symbol=signal.symbol,
        timeframe=signal.timeframe,
        direction=signal.direction,
        strength=signal.strength,
        reason=signal.reason,
        indicator_snapshot=snapshot,
    )


def _index_by_timestamp(signals: list[Signal]) -> dict[pd.Timestamp, list[Signal]]:
    by_ts: dict[pd.Timestamp, list[Signal]] = defaultdict(list)
    for signal in signals:
        by_ts[signal.timestamp].append(signal)
    return by_ts


def _flat_override(gate: Signal, regime: MarketRegime) -> Signal:
    snapshot = dict(gate.indicator_snapshot)
    snapshot["regime"] = _regime_code(regime)
    return Signal(
        timestamp=gate.timestamp,
        symbol=gate.symbol,
        timeframe=gate.timeframe,
        direction=Direction.FLAT,
        strength=0.0,
        reason=gate.reason,
        indicator_snapshot=snapshot,
    )


def _combine_bar(
    *,
    timestamp: pd.Timestamp,
    regime: MarketRegime,
    trend_by_ts: dict[pd.Timestamp, list[Signal]],
    ma_by_ts: dict[pd.Timestamp, list[Signal]],
    mr_by_ts: dict[pd.Timestamp, list[Signal]],
    gate_by_ts: dict[pd.Timestamp, list[Signal]],
) -> list[Signal]:
    gate_list = gate_by_ts.get(timestamp)
    if not gate_list:
        return []

    gate = gate_list[0]
    if gate.strength == 0.0:
        return [_flat_override(gate, regime)]

    if regime is MarketRegime.TREND:
        candidates = list(trend_by_ts.get(timestamp, [])) + list(
            ma_by_ts.get(timestamp, [])
        )
    else:
        candidates = list(mr_by_ts.get(timestamp, []))

    return [_annotate(sig, regime) for sig in candidates]


def generate_strategy_signals(df: pd.DataFrame, config: StrategyConfig) -> list[Signal]:
    """Batch: detect regime, mux Phase 2 primitives, apply volatility gate."""
    if df.empty:
        return []

    adx_df = adx(df, ADXParams(period=config.regime.adx_period))
    regimes = detect_regime(adx_df["adx"], config.regime)

    trend_by_ts = _index_by_timestamp(trend_filter(df, config.trend_filter))
    ma_by_ts = _index_by_timestamp(ma_cross(df, config.ma_cross))
    mr_by_ts = _index_by_timestamp(mean_reversion_trigger(df, config.mean_reversion))
    gate_by_ts = _index_by_timestamp(volatility_gate(df, config.volatility_gate))

    out: list[Signal] = []
    for i in range(len(df)):
        ts = pd.Timestamp(df["timestamp"].iloc[i])
        regime = regimes.iloc[i]
        assert isinstance(regime, MarketRegime)
        out.extend(
            _combine_bar(
                timestamp=ts,
                regime=regime,
                trend_by_ts=trend_by_ts,
                ma_by_ts=ma_by_ts,
                mr_by_ts=mr_by_ts,
                gate_by_ts=gate_by_ts,
            )
        )
    return out


def generate_strategy_signals_incremental(
    window_df: pd.DataFrame,
    config: StrategyConfig,
    regime_state: RegimeState,
) -> list[Signal]:
    """Update persisted regime and return signals for the latest live bar."""
    if window_df.empty:
        return []

    adx_df = adx(window_df, ADXParams(period=config.regime.adx_period))
    last_adx = adx_df["adx"].iloc[-1]
    regime = regime_state.update(
        float(last_adx) if not pd.isna(last_adx) else float("nan")
    )

    last_ts = pd.Timestamp(window_df["timestamp"].iloc[-1])
    trend_by_ts = _index_by_timestamp(trend_filter(window_df, config.trend_filter))
    ma_by_ts = _index_by_timestamp(ma_cross(window_df, config.ma_cross))
    mr_by_ts = _index_by_timestamp(
        mean_reversion_trigger(window_df, config.mean_reversion)
    )
    gate_by_ts = _index_by_timestamp(volatility_gate(window_df, config.volatility_gate))

    return _combine_bar(
        timestamp=last_ts,
        regime=regime,
        trend_by_ts=trend_by_ts,
        ma_by_ts=ma_by_ts,
        mr_by_ts=mr_by_ts,
        gate_by_ts=gate_by_ts,
    )


__all__ = [
    "EntrySignal",
    "IndicatorSnapshot",
    "SignalEngine",
    "generate_strategy_signals",
    "generate_strategy_signals_incremental",
    "strategy_required_window_size",
]
