"""Tests for EmaRsiStrategy crossover and regime filtering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.strategies import EmaRsiStrategy, Signal


def _ohlcv_from_closes(closes: list[float]) -> pd.DataFrame:
    n = len(closes)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    arr = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(hours=i) for i in range(n)],
            "open": arr,
            "high": arr + 0.5,
            "low": arr - 0.5,
            "close": arr,
            "volume": np.full(n, 1000.0),
        }
    )


def _patch_cross_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast crosses above slow on the last bar; RSI confirmatory."""

    def fake_ema(series: pd.Series, period: int) -> pd.Series:
        _ = series
        if period == 2:  # fast
            return pd.Series([9.0, 9.5, 11.0])
        return pd.Series([10.0, 10.0, 10.0])  # slow

    def fake_rsi(series: pd.Series, period: int) -> pd.Series:
        _ = series, period
        return pd.Series([50.0, 51.0, 55.0])

    monkeypatch.setattr("engine.strategies.ema_rsi.ema", fake_ema)
    monkeypatch.setattr("engine.strategies.ema_rsi.rsi", fake_rsi)


class TestEmaRsiCrossover:
    def test_buy_on_cross_up_with_rsi(self, monkeypatch: pytest.MonkeyPatch) -> None:
        df = _ohlcv_from_closes([10.0, 10.0, 11.0])
        _patch_cross_up(monkeypatch)
        strat = EmaRsiStrategy(
            fast_ema=2,
            slow_ema=3,
            rsi_period=2,
            use_regime_filter=False,
        )
        assert strat.generate_signal(df) is Signal.BUY

    def test_sell_on_cross_down(self, monkeypatch: pytest.MonkeyPatch) -> None:
        df = _ohlcv_from_closes([11.0, 11.0, 10.0])

        def fake_ema(series: pd.Series, period: int) -> pd.Series:
            _ = series
            if period == 2:  # fast
                return pd.Series([11.0, 11.0, 9.0])
            return pd.Series([10.0, 10.0, 10.0])  # slow

        def fake_rsi(series: pd.Series, period: int) -> pd.Series:
            _ = series, period
            return pd.Series([60.0, 55.0, 52.0])  # above sell threshold

        monkeypatch.setattr("engine.strategies.ema_rsi.ema", fake_ema)
        monkeypatch.setattr("engine.strategies.ema_rsi.rsi", fake_rsi)

        strat = EmaRsiStrategy(
            fast_ema=2,
            slow_ema=3,
            rsi_period=2,
            use_regime_filter=False,
        )
        assert strat.generate_signal(df) is Signal.SELL

    def test_sell_on_rsi_weakness(self, monkeypatch: pytest.MonkeyPatch) -> None:
        df = _ohlcv_from_closes([10.0, 10.5, 10.2])

        def fake_ema(series: pd.Series, period: int) -> pd.Series:
            _ = series
            if period == 2:
                return pd.Series([10.5, 10.6, 10.7])
            return pd.Series([10.0, 10.1, 10.2])  # fast stays above; no cross

        def fake_rsi(series: pd.Series, period: int) -> pd.Series:
            _ = series, period
            return pd.Series([45.0, 42.0, 35.0])

        monkeypatch.setattr("engine.strategies.ema_rsi.ema", fake_ema)
        monkeypatch.setattr("engine.strategies.ema_rsi.rsi", fake_rsi)

        strat = EmaRsiStrategy(
            fast_ema=2,
            slow_ema=3,
            rsi_period=2,
            rsi_sell_threshold=40.0,
            use_regime_filter=False,
        )
        assert strat.generate_signal(df) is Signal.SELL

    def test_hold_when_no_trigger(self, monkeypatch: pytest.MonkeyPatch) -> None:
        df = _ohlcv_from_closes([10.0, 10.1, 10.2])

        def fake_ema(series: pd.Series, period: int) -> pd.Series:
            _ = series
            if period == 2:
                return pd.Series([10.2, 10.3, 10.4])
            return pd.Series([10.0, 10.1, 10.2])

        def fake_rsi(series: pd.Series, period: int) -> pd.Series:
            _ = series, period
            return pd.Series([50.0, 51.0, 52.0])

        monkeypatch.setattr("engine.strategies.ema_rsi.ema", fake_ema)
        monkeypatch.setattr("engine.strategies.ema_rsi.rsi", fake_rsi)

        strat = EmaRsiStrategy(
            fast_ema=2,
            slow_ema=3,
            rsi_period=2,
            use_regime_filter=False,
        )
        assert strat.generate_signal(df) is Signal.HOLD


class TestEmaRsiRegimeFilter:
    def test_regime_filter_forces_hold_on_valid_cross(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        df = _ohlcv_from_closes([10.0, 10.0, 11.0])
        _patch_cross_up(monkeypatch)

        def fake_adx(frame: pd.DataFrame, period: int) -> pd.Series:
            _ = frame, period
            return pd.Series([20.0, 20.0, 20.0])  # below threshold 25

        monkeypatch.setattr("engine.strategies.ema_rsi.adx", fake_adx)

        strat = EmaRsiStrategy(
            fast_ema=2,
            slow_ema=3,
            rsi_period=2,
            adx_period=2,
            adx_threshold=25.0,
            use_regime_filter=True,
        )
        assert strat.generate_signal(df) is Signal.HOLD

    def test_buy_when_adx_above_threshold(self, monkeypatch: pytest.MonkeyPatch) -> None:
        df = _ohlcv_from_closes([10.0, 10.0, 11.0])
        _patch_cross_up(monkeypatch)

        def fake_adx(frame: pd.DataFrame, period: int) -> pd.Series:
            _ = frame, period
            return pd.Series([30.0, 30.0, 30.0])

        monkeypatch.setattr("engine.strategies.ema_rsi.adx", fake_adx)

        strat = EmaRsiStrategy(
            fast_ema=2,
            slow_ema=3,
            rsi_period=2,
            adx_period=2,
            use_regime_filter=True,
        )
        assert strat.generate_signal(df) is Signal.BUY

    def test_invalid_fast_slow_raises(self) -> None:
        with pytest.raises(ValueError, match="fast_ema"):
            EmaRsiStrategy(fast_ema=21, slow_ema=9)

    def test_hold_on_short_dataframe(self) -> None:
        strat = EmaRsiStrategy(use_regime_filter=False)
        df = _ohlcv_from_closes([10.0])
        assert strat.generate_signal(df) is Signal.HOLD

    def test_warmup_includes_adx(self) -> None:
        strat = EmaRsiStrategy(use_regime_filter=True, adx_period=14, slow_ema=21)
        assert strat.warmup_bars() == 28
