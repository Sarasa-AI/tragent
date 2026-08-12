"""Series/period indicator facade APIs (Phase 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.config import ADXParams, ATRParams, EMAParams, RSIParams
from engine.indicators.adx import adx, minus_di, plus_di
from engine.indicators.atr import atr
from engine.indicators.ma import ema as ema_df
from engine.indicators.moving_average import ema
from engine.indicators.rsi import rsi
from tests.conftest import make_ohlcv, talib_available


class TestEmaFacade:
    def test_hand_computed_period_3(self) -> None:
        # closes: 10, 11, 12, 13, 14
        # SMA seed at i=2: (10+11+12)/3 = 11
        # alpha = 2/(3+1) = 0.5
        # i=3: 0.5*13 + 0.5*11 = 12
        # i=4: 0.5*14 + 0.5*12 = 13
        closes = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0])
        result = ema(closes, 3)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == pytest.approx(11.0)
        assert result.iloc[3] == pytest.approx(12.0)
        assert result.iloc[4] == pytest.approx(13.0)

    def test_matches_legacy_df_api(self) -> None:
        df = make_ohlcv(40, seed=7)
        series_result = ema(df["close"], 9)
        legacy = ema_df(df, EMAParams(period=9, source="close"))
        np.testing.assert_allclose(series_result.values, legacy.values, equal_nan=True)

    def test_invalid_period(self) -> None:
        with pytest.raises(ValueError, match="period"):
            ema(pd.Series([1.0, 2.0, 3.0]), 0)


class TestRsiFacade:
    def test_hand_computed_period_2(self) -> None:
        # closes: 10, 12, 11, 13
        # deltas: nan, +2, -1, +2
        # gains:  nan,  2,  0,  2
        # losses: nan,  0,  1,  0
        # Wilder seed at i=2 (period=2): avg_gain=(2+0)/2=1, avg_loss=(0+1)/2=0.5
        # RSI[2] = 100 - 100/(1+1/0.5) = 100 - 100/3 ≈ 66.6667
        # i=3: avg_gain=(1*1+2)/2=1.5, avg_loss=(0.5*1+0)/2=0.25
        # RSI[3] = 100 - 100/(1+1.5/0.25) = 100 - 100/7 ≈ 85.7143
        closes = pd.Series([10.0, 12.0, 11.0, 13.0])
        result = rsi(closes, 2)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == pytest.approx(100.0 - 100.0 / 3.0)
        assert result.iloc[3] == pytest.approx(100.0 - 100.0 / 7.0)

    def test_matches_legacy_params_api(self) -> None:
        df = make_ohlcv(50, seed=3)
        facade = rsi(df["close"], 14)
        legacy = rsi(df, RSIParams(period=14))
        np.testing.assert_allclose(facade.values, legacy.values, equal_nan=True)

    def test_type_errors(self) -> None:
        df = make_ohlcv(20, seed=1)
        with pytest.raises(TypeError):
            rsi(df["close"], RSIParams(period=14))  # type: ignore[call-overload]
        with pytest.raises(TypeError):
            rsi(df, 14)  # type: ignore[call-overload]


class TestAtrFacade:
    def test_hand_computed_period_2(self) -> None:
        # Bars (o,h,l,c): ignore open for ATR
        # 1: h=11,l=9,c=10
        # 2: h=12,l=10,c=11  TR=max(2, |12-10|, |10-10|)=2
        # 3: h=13,l=11,c=12  TR=max(2, |13-11|, |11-11|)=2
        # 4: h=12,l=10,c=11  TR=max(2, |12-12|, |10-12|)=2
        # Wilder ATR seed at i=2 (period=2): mean(TR[1], TR[2]) — TR[0] is NaN
        # true_range: i0 = high-low = 2; i1=2; i2=2; i3=2
        # Wilder seed at index period-1? wilder_smooth_vectorized seeds at index period
        # for first valid (period bars of TR after first NaN from prev_close).
        df = pd.DataFrame(
            {
                "high": [11.0, 12.0, 13.0, 12.0],
                "low": [9.0, 10.0, 11.0, 10.0],
                "close": [10.0, 11.0, 12.0, 11.0],
            }
        )
        result = atr(df, 2)
        legacy = atr(df, ATRParams(period=2))
        np.testing.assert_allclose(result.values, legacy.values, equal_nan=True)
        # First valid ATR at index period (=2) for period=2 (min_bars = period+1)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert not np.isnan(result.iloc[2])

    def test_matches_legacy(self) -> None:
        df = make_ohlcv(40, seed=5)
        np.testing.assert_allclose(
            atr(df, 14).values,
            atr(df, ATRParams(period=14)).values,
            equal_nan=True,
        )


class TestAdxFacade:
    def test_period_api_returns_series(self) -> None:
        df = make_ohlcv(60, seed=9, monotonic_up=True)
        line = adx(df, 14)
        assert isinstance(line, pd.Series)
        frame = adx(df, ADXParams(period=14))
        np.testing.assert_allclose(line.values, frame["adx"].values, equal_nan=True)

    def test_plus_minus_di_helpers(self) -> None:
        df = make_ohlcv(60, seed=9, monotonic_up=True)
        frame = adx(df, ADXParams(period=14))
        np.testing.assert_allclose(plus_di(df, 14).values, frame["plus_di"].values, equal_nan=True)
        np.testing.assert_allclose(
            minus_di(df, 14).values, frame["minus_di"].values, equal_nan=True
        )

    @pytest.mark.skipif(not talib_available(), reason="TA-Lib not installed")
    def test_adx_line_matches_talib_when_available(self) -> None:
        import talib

        df = make_ohlcv(80, seed=11)
        ours = adx(df, 14)
        ref = talib.ADX(
            df["high"].to_numpy(dtype=float),
            df["low"].to_numpy(dtype=float),
            df["close"].to_numpy(dtype=float),
            timeperiod=14,
        )
        np.testing.assert_allclose(ours.values, ref, rtol=1e-5, equal_nan=True)
