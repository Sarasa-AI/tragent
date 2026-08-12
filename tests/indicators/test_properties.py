"""Property-based indicator tests."""

from __future__ import annotations

import pandas as pd

from engine.config import ADXParams, ATRParams, BollingerParams, RSIParams
from engine.indicators.adx import adx
from engine.indicators.atr import atr
from engine.indicators.bollinger import bollinger_bands
from engine.indicators.rsi import rsi
from tests.conftest import make_ohlcv


class TestProperties:
    def test_constant_atr_zero(self):
        df = make_ohlcv(30, constant=True)
        result = atr(df, ATRParams(14))
        assert (result.dropna() == 0.0).all()

    def test_constant_bb_zero_bandwidth(self):
        df = make_ohlcv(30, constant=True)
        result = bollinger_bands(df, BollingerParams(20))
        assert (result["bandwidth"].dropna() == 0.0).all()

    def test_empty_df_no_crash(self):
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        atr(df, ATRParams(14))
        rsi(df, RSIParams(14))
        bollinger_bands(df, BollingerParams(20))
        adx(df, ADXParams(14))

    def test_duplicate_timestamps(self):
        df = make_ohlcv(20)
        df = pd.concat([df, df.iloc[[-1]]], ignore_index=True)
        result = rsi(df, RSIParams(14))
        assert len(result) == len(df)

    def test_shorter_than_period(self):
        df = make_ohlcv(5)
        assert rsi(df, RSIParams(14)).isna().all()
