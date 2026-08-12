"""Tests for bounded RollingWindow."""

from __future__ import annotations

import warnings

import pytest

from engine.config import MACrossParams, VolatilityGateParams
from engine.signals.primitives import compute_signals, ma_cross
from engine.signals.window import RollingWindow, required_window_size, validate_window_size
from tests.conftest import make_ohlcv


class TestRollingWindow:
    def test_memory_cap(self):
        params = VolatilityGateParams(percentile_lookback=50)
        window = RollingWindow.from_params(params)
        df = make_ohlcv(10_000)

        for i in range(len(df)):
            window.append(df.iloc[i])
            assert len(window.df) <= window.max_bars

        assert len(window.df) == window.max_bars

    def test_fifo_eviction(self):
        params = VolatilityGateParams(percentile_lookback=10)
        window = RollingWindow(max_bars=required_window_size(params))
        df = make_ohlcv(100)

        for i in range(len(df)):
            window.append(df.iloc[i])

        expected_oldest = df["timestamp"].iloc[-window.max_bars]
        assert window.df["timestamp"].iloc[0] == expected_oldest

    def test_from_params(self):
        params = VolatilityGateParams(percentile_lookback=252)
        window = RollingWindow.from_params(params)
        assert window.max_bars == required_window_size(params)
        # ATR warm-up + percentile lookback + margin
        assert window.max_bars == 15 + 252 + 1


class TestRequiredWindowSize:
    def test_unknown_params_type_raises(self):
        with pytest.raises(TypeError, match="Unknown params type"):
            required_window_size(object())  # type: ignore[arg-type]

    def test_volatility_includes_atr_warmup(self):
        params = VolatilityGateParams(atr_period=14, percentile_lookback=50)
        assert required_window_size(params) == 15 + 50 + 1


class TestValidateWindowSize:
    def test_warns_when_oversized(self):
        df = make_ohlcv(100)
        params = MACrossParams()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            validate_window_size(df, params, strict_window=False)
            assert any("required_window_size" in str(w.message) for w in caught)

    def test_strict_raises_when_oversized(self):
        df = make_ohlcv(100)
        params = MACrossParams()
        with pytest.raises(ValueError, match="required_window_size"):
            validate_window_size(df, params, strict_window=True)

    def test_compute_signals_strict_raises(self):
        df = make_ohlcv(100)
        with pytest.raises(ValueError):
            compute_signals(df, ma_cross, MACrossParams(), strict_window=True)
