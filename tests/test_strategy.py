"""Unified strategy engine tests: regime mux, vol gate, batch/incremental parity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.config import (
    MACrossParams,
    MeanReversionParams,
    RegimeParams,
    StrategyConfig,
    TrendFilterParams,
    VolatilityGateParams,
)
from engine.regime import MarketRegime, RegimeState
from engine.signals.types import Direction, Signal
from engine.signals.window import RollingWindow
from engine.strategy import (
    generate_strategy_signals,
    generate_strategy_signals_incremental,
    strategy_required_window_size,
)
from tests.conftest import make_ohlcv


def _signals_equal(a: list[Signal], b: list[Signal]) -> bool:
    if len(a) != len(b):
        return False
    for sa, sb in zip(a, b, strict=True):
        if sa.timestamp != sb.timestamp or sa.direction != sb.direction:
            return False
        if abs(sa.strength - sb.strength) > 1e-9:
            return False
        if sa.reason != sb.reason:
            return False
        if set(sa.indicator_snapshot) != set(sb.indicator_snapshot):
            return False
        for key in sa.indicator_snapshot:
            if abs(sa.indicator_snapshot[key] - sb.indicator_snapshot[key]) > 1e-6:
                return False
    return True


def _sig(
    ts: pd.Timestamp,
    direction: Direction,
    *,
    strength: float = 1.0,
    reason: str = "test",
    snapshot: dict[str, float] | None = None,
) -> Signal:
    return Signal(
        timestamp=ts,
        symbol="BTC/USDT",
        timeframe="4h",
        direction=direction,
        strength=strength,
        reason=reason,
        indicator_snapshot=snapshot or {},
    )


class TestStrategySuppression:
    def test_trend_signals_suppressed_in_mean_reversion(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        df = make_ohlcv(5, constant=True)
        ts0 = pd.Timestamp(df["timestamp"].iloc[0])
        ts1 = pd.Timestamp(df["timestamp"].iloc[1])

        # Force all bars into MEAN_REVERSION
        monkeypatch.setattr(
            "engine.strategy.detect_regime",
            lambda adx_series, params: pd.Series(
                [MarketRegime.MEAN_REVERSION] * len(adx_series),
                index=adx_series.index,
            ),
        )
        monkeypatch.setattr(
            "engine.strategy.adx",
            lambda df, params: pd.DataFrame(
                {"adx": [15.0] * len(df), "plus_di": [10.0] * len(df), "minus_di": [5.0] * len(df)},
                index=df.index,
            ),
        )
        monkeypatch.setattr(
            "engine.strategy.trend_filter",
            lambda df, params: [_sig(ts0, Direction.LONG, reason="trend")],
        )
        monkeypatch.setattr(
            "engine.strategy.ma_cross",
            lambda df, params: [_sig(ts0, Direction.SHORT, reason="cross")],
        )
        monkeypatch.setattr(
            "engine.strategy.mean_reversion_trigger",
            lambda df, params: [_sig(ts1, Direction.LONG, reason="mr")],
        )
        monkeypatch.setattr(
            "engine.strategy.volatility_gate",
            lambda df, params: [
                _sig(ts0, Direction.FLAT, strength=1.0, reason="open", snapshot={"atr": 1.0}),
                _sig(ts1, Direction.FLAT, strength=1.0, reason="open", snapshot={"atr": 1.0}),
            ],
        )

        out = generate_strategy_signals(df, StrategyConfig())
        reasons = {s.reason for s in out}
        assert "trend" not in reasons
        assert "cross" not in reasons
        assert "mr" in reasons
        assert all(s.indicator_snapshot.get("regime") == 0.0 for s in out)

    def test_mean_reversion_suppressed_in_trend(self, monkeypatch: pytest.MonkeyPatch):
        df = make_ohlcv(5, constant=True)
        ts0 = pd.Timestamp(df["timestamp"].iloc[0])
        ts1 = pd.Timestamp(df["timestamp"].iloc[1])

        monkeypatch.setattr(
            "engine.strategy.detect_regime",
            lambda adx_series, params: pd.Series(
                [MarketRegime.TREND] * len(adx_series),
                index=adx_series.index,
            ),
        )
        monkeypatch.setattr(
            "engine.strategy.adx",
            lambda df, params: pd.DataFrame(
                {"adx": [30.0] * len(df), "plus_di": [20.0] * len(df), "minus_di": [5.0] * len(df)},
                index=df.index,
            ),
        )
        monkeypatch.setattr(
            "engine.strategy.trend_filter",
            lambda df, params: [_sig(ts0, Direction.LONG, reason="trend")],
        )
        monkeypatch.setattr(
            "engine.strategy.ma_cross",
            lambda df, params: [_sig(ts0, Direction.LONG, reason="cross")],
        )
        monkeypatch.setattr(
            "engine.strategy.mean_reversion_trigger",
            lambda df, params: [_sig(ts1, Direction.SHORT, reason="mr")],
        )
        monkeypatch.setattr(
            "engine.strategy.volatility_gate",
            lambda df, params: [
                _sig(ts0, Direction.FLAT, strength=1.0, reason="open", snapshot={"atr": 1.0}),
                _sig(ts1, Direction.FLAT, strength=1.0, reason="open", snapshot={"atr": 1.0}),
            ],
        )

        out = generate_strategy_signals(df, StrategyConfig())
        reasons = {s.reason for s in out}
        assert "mr" not in reasons
        assert "trend" in reasons
        assert "cross" in reasons
        assert all(s.indicator_snapshot.get("regime") == 1.0 for s in out)


class TestVolatilityGateOverride:
    def test_closed_gate_overrides_to_flat(self, monkeypatch: pytest.MonkeyPatch):
        df = make_ohlcv(3, constant=True)
        ts0 = pd.Timestamp(df["timestamp"].iloc[0])

        monkeypatch.setattr(
            "engine.strategy.detect_regime",
            lambda adx_series, params: pd.Series(
                [MarketRegime.TREND] * len(adx_series),
                index=adx_series.index,
            ),
        )
        monkeypatch.setattr(
            "engine.strategy.adx",
            lambda df, params: pd.DataFrame(
                {"adx": [30.0] * len(df), "plus_di": [20.0] * len(df), "minus_di": [5.0] * len(df)},
                index=df.index,
            ),
        )
        monkeypatch.setattr(
            "engine.strategy.trend_filter",
            lambda df, params: [_sig(ts0, Direction.LONG, reason="trend")],
        )
        monkeypatch.setattr(
            "engine.strategy.ma_cross",
            lambda df, params: [],
        )
        monkeypatch.setattr(
            "engine.strategy.mean_reversion_trigger",
            lambda df, params: [],
        )
        monkeypatch.setattr(
            "engine.strategy.volatility_gate",
            lambda df, params: [
                _sig(
                    ts0,
                    Direction.FLAT,
                    strength=0.0,
                    reason="ATR percentile 5.0 outside gate",
                    snapshot={"atr": 1.0, "atr_percentile": 5.0},
                )
            ],
        )

        out = generate_strategy_signals(df, StrategyConfig())
        assert len(out) == 1
        assert out[0].direction is Direction.FLAT
        assert out[0].strength == 0.0
        assert out[0].indicator_snapshot["regime"] == 1.0

    def test_missing_gate_suppresses_directional(self, monkeypatch: pytest.MonkeyPatch):
        df = make_ohlcv(3, constant=True)
        ts0 = pd.Timestamp(df["timestamp"].iloc[0])

        monkeypatch.setattr(
            "engine.strategy.detect_regime",
            lambda adx_series, params: pd.Series(
                [MarketRegime.TREND] * len(adx_series),
                index=adx_series.index,
            ),
        )
        monkeypatch.setattr(
            "engine.strategy.adx",
            lambda df, params: pd.DataFrame(
                {"adx": [30.0] * len(df), "plus_di": [20.0] * len(df), "minus_di": [5.0] * len(df)},
                index=df.index,
            ),
        )
        monkeypatch.setattr(
            "engine.strategy.trend_filter",
            lambda df, params: [_sig(ts0, Direction.LONG, reason="trend")],
        )
        monkeypatch.setattr("engine.strategy.ma_cross", lambda df, params: [])
        monkeypatch.setattr("engine.strategy.mean_reversion_trigger", lambda df, params: [])
        monkeypatch.setattr("engine.strategy.volatility_gate", lambda df, params: [])

        assert generate_strategy_signals(df, StrategyConfig()) == []


class TestStrategyParity:
    def test_batch_matches_incremental_on_growing_prefix(self):
        # Shorter vol lookback so synthetic series is practical.
        # Growing window (no eviction) keeps Wilder ADX identical to prefix batch.
        config = StrategyConfig(
            volatility_gate=VolatilityGateParams(percentile_lookback=20),
            trend_filter=TrendFilterParams(adx_threshold=10.0),
            ma_cross=MACrossParams(fast_period=5, slow_period=15),
            mean_reversion=MeanReversionParams(
                rsi_oversold=40.0,
                rsi_overbought=60.0,
            ),
            regime=RegimeParams(trend_threshold=25.0, mean_reversion_threshold=20.0),
        )
        closes = np.concatenate(
            [
                np.linspace(100.0, 130.0, 40),
                np.linspace(130.0, 90.0, 40),
                np.linspace(90.0, 140.0, 50),
            ]
        )
        df = make_ohlcv(len(closes), constant=True)
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = df[col].astype(float)
        df["close"] = closes
        df["open"] = closes
        df["high"] = closes + 1.0
        df["low"] = closes - 1.0

        window = RollingWindow(max_bars=len(df))
        state = RegimeState(config.regime)
        saw_signal = False
        for i in range(len(df)):
            view = window.append(df.iloc[i])
            inc = generate_strategy_signals_incremental(view, config, state)
            batch = generate_strategy_signals(view, config)
            last_ts = pd.Timestamp(df["timestamp"].iloc[i])
            batch_last = [s for s in batch if s.timestamp == last_ts]
            assert _signals_equal(inc, batch_last), f"mismatch at bar {i}"
            if inc:
                saw_signal = True
        assert saw_signal, "expected at least one strategy signal"

    def test_empty_dataframe(self):
        assert generate_strategy_signals(pd.DataFrame(), StrategyConfig()) == []
        state = RegimeState(RegimeParams())
        assert (
            generate_strategy_signals_incremental(pd.DataFrame(), StrategyConfig(), state)
            == []
        )

    def test_required_window_is_max_of_children(self):
        config = StrategyConfig(
            volatility_gate=VolatilityGateParams(percentile_lookback=252),
        )
        size = strategy_required_window_size(config)
        # Vol gate dominates with default 252 lookback
        assert size >= 252
