"""Unit tests for signal primitives using deterministic mock OHLCV."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.config import (
    MACrossParams,
    MeanReversionParams,
    TrendFilterParams,
    VolatilityGateParams,
)
from engine.signals.primitives import (
    ma_cross,
    mean_reversion_trigger,
    trend_filter,
    volatility_gate,
)
from engine.signals.types import Direction, Signal
from tests.conftest import make_ohlcv


def _with_closes(closes: np.ndarray, *, start_price: float = 100.0) -> pd.DataFrame:
    """Build OHLCV with explicit float close path (no int64 coercion)."""
    closes = np.asarray(closes, dtype=float)
    df = make_ohlcv(len(closes), constant=True, start_price=start_price)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df["close"] = closes
    df["open"] = closes
    df["high"] = closes + 0.5
    df["low"] = closes - 0.5
    return df


class TestSignalType:
    def test_strength_must_be_unit_interval(self):
        with pytest.raises(ValueError, match="strength must be in"):
            Signal(
                timestamp=pd.Timestamp("2024-01-01", tz="UTC"),
                symbol="BTC/USDT",
                timeframe="4h",
                direction=Direction.LONG,
                strength=1.5,
                reason="bad",
                indicator_snapshot={},
            )

    def test_frozen_immutable(self):
        s = Signal(
            timestamp=pd.Timestamp("2024-01-01", tz="UTC"),
            symbol="BTC/USDT",
            timeframe="4h",
            direction=Direction.FLAT,
            strength=0.5,
            reason="ok",
            indicator_snapshot={"atr": 1.0},
        )
        with pytest.raises(Exception):
            s.strength = 0.9  # type: ignore[misc]


class TestTrendFilter:
    def test_long_on_monotonic_uptrend(self):
        df = make_ohlcv(60, monotonic_up=True)
        params = TrendFilterParams(adx_period=14, adx_threshold=10.0)
        signals = trend_filter(df, params)

        assert len(signals) > 0
        assert all(s.direction == Direction.LONG for s in signals)
        assert all(0.0 <= s.strength <= 1.0 for s in signals)
        assert all("adx" in s.indicator_snapshot for s in signals)
        assert all(s.indicator_snapshot["plus_di"] > s.indicator_snapshot["minus_di"] for s in signals)
        assert all(s.symbol == "BTC/USDT" for s in signals)
        assert all(s.timeframe == "4h" for s in signals)

    def test_short_on_monotonic_downtrend(self):
        df = make_ohlcv(60, monotonic_up=True)
        for col in ("open", "high", "low", "close"):
            df[col] = df[col].astype(float)
        df["close"] = df["close"].iloc[::-1].to_numpy()
        df["open"] = df["close"]
        df["high"] = df["close"] + 1.0
        df["low"] = df["close"] - 1.0

        signals = trend_filter(df, TrendFilterParams(adx_period=14, adx_threshold=10.0))
        assert len(signals) > 0
        assert all(s.direction == Direction.SHORT for s in signals)
        assert all(s.indicator_snapshot["minus_di"] > s.indicator_snapshot["plus_di"] for s in signals)

    def test_warmup_returns_empty(self):
        df = make_ohlcv(10)
        assert trend_filter(df, TrendFilterParams()) == []

    def test_below_threshold_emits_nothing(self):
        df = make_ohlcv(60, constant=True)
        signals = trend_filter(df, TrendFilterParams(adx_period=14, adx_threshold=50.0))
        assert signals == []

    def test_adx_at_threshold_skipped(self):
        # Monotonic uptrend yields ADX == 100; threshold 100 hits <= branch.
        df = make_ohlcv(60, monotonic_up=True)
        signals = trend_filter(df, TrendFilterParams(adx_period=14, adx_threshold=100.0))
        assert signals == []


class TestMeanReversion:
    def test_rsi_oversold_emits_long(self):
        closes = np.concatenate([np.full(40, 100.0), np.linspace(100.0, 40.0, 20)])
        df = _with_closes(closes)
        params = MeanReversionParams(
            rsi_period=14,
            bb_period=20,
            rsi_oversold=40.0,
            rsi_overbought=70.0,
        )
        signals = mean_reversion_trigger(df, params)

        assert len(signals) > 0
        longs = [s for s in signals if s.direction == Direction.LONG]
        assert len(longs) > 0
        assert any("RSI" in s.reason and "< 40" in s.reason for s in longs)
        assert all(0.0 <= s.strength <= 1.0 for s in signals)
        assert all({"pct_b", "rsi"} <= set(s.indicator_snapshot) for s in signals)

    def test_rsi_overbought_emits_short(self):
        closes = np.concatenate([np.full(40, 100.0), np.linspace(100.0, 200.0, 20)])
        df = _with_closes(closes)
        params = MeanReversionParams(
            rsi_period=14,
            bb_period=20,
            rsi_oversold=20.0,
            rsi_overbought=60.0,
        )
        signals = mean_reversion_trigger(df, params)
        shorts = [s for s in signals if s.direction == Direction.SHORT and "RSI" in s.reason]
        assert len(shorts) > 0
        assert all(s.indicator_snapshot["rsi"] > 60.0 for s in shorts)

    def test_pct_b_cross_below_zero_emits_long(self):
        rng = np.random.default_rng(0)
        closes = 100.0 + rng.normal(0, 1.0, 50)
        closes[40:] = 50.0
        df = _with_closes(closes)
        # Disable RSI path so %B branch is isolated.
        params = MeanReversionParams(
            rsi_period=14,
            bb_period=20,
            rsi_oversold=-1.0,
            rsi_overbought=101.0,
        )
        signals = mean_reversion_trigger(df, params)
        assert any(s.direction == Direction.LONG and s.reason == "%B crossed below 0" for s in signals)

    def test_pct_b_cross_above_one_emits_short(self):
        rng = np.random.default_rng(1)
        closes = 100.0 + rng.normal(0, 1.0, 50)
        closes[40:] = 150.0
        df = _with_closes(closes)
        params = MeanReversionParams(
            rsi_period=14,
            bb_period=20,
            rsi_oversold=-1.0,
            rsi_overbought=101.0,
        )
        signals = mean_reversion_trigger(df, params)
        assert any(s.direction == Direction.SHORT and s.reason == "%B crossed above 1" for s in signals)

    def test_warmup_returns_empty(self):
        assert mean_reversion_trigger(make_ohlcv(10), MeanReversionParams()) == []


class TestVolatilityGate:
    def test_flat_pass_fail_strengths(self):
        df = make_ohlcv(200, seed=7)
        params = VolatilityGateParams(
            atr_period=14,
            percentile_lookback=50,
            low_pct=10.0,
            high_pct=90.0,
        )
        signals = volatility_gate(df, params)

        assert len(signals) > 0
        assert all(s.direction == Direction.FLAT for s in signals)
        assert set(s.strength for s in signals) <= {0.0, 1.0}
        assert any(s.strength == 1.0 for s in signals)
        assert any(s.strength == 0.0 for s in signals)
        assert all({"atr", "atr_percentile"} <= set(s.indicator_snapshot) for s in signals)

        for s in signals:
            pct = s.indicator_snapshot["atr_percentile"]
            if s.strength == 1.0:
                assert 10.0 <= pct <= 90.0
                assert "in [" in s.reason
            else:
                assert pct < 10.0 or pct > 90.0
                assert "outside gate" in s.reason

    def test_warmup_returns_empty(self):
        assert volatility_gate(make_ohlcv(20), VolatilityGateParams()) == []


class TestMACross:
    def test_confirmed_crossover_on_bar_close(self):
        closes = np.concatenate([np.linspace(100.0, 50.0, 40), np.linspace(50.0, 120.0, 40)])
        df = _with_closes(closes)
        params = MACrossParams(
            fast_period=5,
            slow_period=20,
            fast_type="sma",
            slow_type="sma",
        )
        signals = ma_cross(df, params)

        assert len(signals) == 1
        s = signals[0]
        assert s.direction == Direction.LONG
        assert s.reason == "MA cross sma(5)/sma(20)"
        assert 0.0 < s.strength <= 1.0
        assert s.indicator_snapshot["fast_ma"] > s.indicator_snapshot["slow_ma"]
        assert s.timestamp == df["timestamp"].iloc[46]

    def test_confirmed_crossunder_on_bar_close(self):
        closes = np.concatenate([np.linspace(50.0, 120.0, 40), np.linspace(120.0, 40.0, 40)])
        df = _with_closes(closes)
        params = MACrossParams(
            fast_period=5,
            slow_period=20,
            fast_type="sma",
            slow_type="sma",
        )
        signals = ma_cross(df, params)

        shorts = [s for s in signals if s.direction == Direction.SHORT]
        assert len(shorts) >= 1
        assert all(s.indicator_snapshot["fast_ma"] < s.indicator_snapshot["slow_ma"] for s in shorts)

    def test_ema_cross_uses_ema_path(self):
        closes = np.concatenate([np.linspace(100.0, 50.0, 40), np.linspace(50.0, 120.0, 40)])
        df = _with_closes(closes)
        params = MACrossParams(fast_period=5, slow_period=20, fast_type="ema", slow_type="ema")
        signals = ma_cross(df, params)
        assert any(s.direction == Direction.LONG for s in signals)
        assert all("ema" in s.reason for s in signals)

    def test_zero_close_clamps_strength(self):
        from engine.signals.primitives import _clamp_strength

        assert _clamp_strength(float("nan")) == 0.0
        assert _clamp_strength(float("inf")) == 0.0

    def test_warmup_returns_empty(self):
        assert ma_cross(make_ohlcv(10), MACrossParams()) == []
