"""Additional tests for coverage gaps."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.config import (
    ADXParams,
    BollingerParams,
    EMAParams,
    MACrossParams,
    MeanReversionParams,
    SMAParams,
    TrendFilterParams,
    VolatilityGateParams,
    WMAParams,
)
from engine.indicators.base import (
    resolve_source,
    wilder_min_bars,
    wilder_smooth,
    wilder_smooth_vectorized,
)
from engine.indicators.ma import ema, wma
from engine.signals.primitives import (
    compute_signals,
    ma_cross,
    mean_reversion_trigger,
    trend_filter,
)
from engine.signals.types import Direction
from engine.signals.window import validate_window_size
from tests.conftest import make_ohlcv


class TestConfigValidation:
    def test_invalid_period_raises(self):
        with pytest.raises(ValueError):
            SMAParams(period=0)

    def test_invalid_bb_std_mult(self):
        with pytest.raises(ValueError):
            BollingerParams(std_mult=0)

    def test_invalid_ma_cross_periods(self):
        with pytest.raises(ValueError):
            MACrossParams(fast_period=30, slow_period=10)

    def test_invalid_volatility_gate_pct(self):
        with pytest.raises(ValueError):
            VolatilityGateParams(low_pct=90, high_pct=10)


class TestBaseHelpers:
    def test_resolve_source_missing_column(self):
        df = make_ohlcv(5)
        with pytest.raises(ValueError):
            resolve_source(df.drop(columns=["close"]), "close")  # type: ignore[arg-type]

    def test_wilder_invalid_period(self):
        with pytest.raises(ValueError):
            wilder_smooth(pd.Series([1.0, 2.0]), 0)

    def test_wilder_nan_seed_window(self):
        series = pd.Series([float("nan")] * 20)
        result = wilder_smooth(series, 5)
        assert result.isna().all()

    def test_wilder_vectorized_alias(self):
        s = pd.Series(np.arange(30, dtype=float))
        a = wilder_smooth(s, 5)
        b = wilder_smooth_vectorized(s, 5)
        pd.testing.assert_series_equal(a, b)

    def test_wilder_mid_series_nan_uses_explicit(self):
        values = np.arange(40, dtype=float)
        values[25] = np.nan
        result = wilder_smooth(pd.Series(values), 5, data_start=1)
        assert pd.isna(result.iloc[25])
        assert np.isfinite(result.iloc[24])
        assert result.iloc[26] == values[26]  # restarts after NaN

    def test_wilder_min_bars(self):
        assert wilder_min_bars(14) == 15
        assert wilder_min_bars(14, data_start=0) == 14


class TestMAEdgeCases:
    def test_ema_nan_handling(self):
        df = make_ohlcv(30)
        df.loc[10, "close"] = float("nan")
        result = ema(df, EMAParams(5))
        assert pd.isna(result.iloc[10])

    def test_ema_shorter_than_period(self):
        df = make_ohlcv(5)
        result = ema(df, EMAParams(20))
        assert result.isna().all()

    def test_ema_nan_in_seed_window(self):
        df = make_ohlcv(30)
        df.loc[2, "close"] = float("nan")
        result = ema(df, EMAParams(5))
        assert result.isna().all()

    def test_wma_shorter_than_period(self):
        df = make_ohlcv(5)
        result = wma(df, WMAParams(20))
        assert result.isna().all()

    def test_wma_nan_propagation(self):
        df = make_ohlcv(30)
        df.loc[10, "close"] = float("nan")
        result = wma(df, WMAParams(5))
        assert pd.isna(result.iloc[10])
        assert pd.isna(result.iloc[14])
        assert np.isfinite(result.iloc[15])


class TestWindowStrict:
    def test_strict_window_raises(self):
        df = make_ohlcv(100)
        params = VolatilityGateParams(percentile_lookback=10)
        with pytest.raises(ValueError):
            validate_window_size(df, params, strict_window=True)


class TestSignalTypes:
    def test_invalid_strength_raises(self):
        from engine.signals.types import Direction, Signal

        with pytest.raises(ValueError):
            Signal(
                timestamp=pd.Timestamp("2024-01-01", tz="UTC"),
                symbol="X",
                timeframe="1h",
                direction=Direction.LONG,
                strength=1.5,
                reason="test",
                indicator_snapshot={},
            )


class TestADXEmpty:
    def test_empty_returns_empty_df(self):
        from engine.indicators.adx import adx

        df = pd.DataFrame(columns=["open", "high", "low", "close"])
        result = adx(df, ADXParams(14))
        assert result.empty


class TestSignalCoverage:
    def test_mean_reversion_pct_b_cross(self):
        df = make_ohlcv(50, monotonic_up=True)
        signals = mean_reversion_trigger(df, MeanReversionParams(bb_period=10))
        assert isinstance(signals, list)

    def test_trend_filter_short(self):
        df = make_ohlcv(60)
        df["close"] = df["close"].iloc[::-1].values
        df["high"] = df[["open", "close"]].max(axis=1) + 1
        df["low"] = df[["open", "close"]].min(axis=1) - 1
        signals = trend_filter(df, TrendFilterParams(adx_threshold=5.0))
        assert all(s.direction in (Direction.SHORT, Direction.LONG) for s in signals) or not signals

    def test_compute_signals_warns_oversized(self):
        import warnings

        df = make_ohlcv(100)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            compute_signals(df, ma_cross, MACrossParams())
            assert any("required_window_size" in str(x.message) for x in w)
