"""Shared lookahead bias tests."""

from __future__ import annotations

import pytest

from engine.config import (
    ADXParams,
    ATRParams,
    BollingerParams,
    EMAParams,
    RSIParams,
    SMAParams,
    WMAParams,
)
from engine.indicators.adx import adx
from engine.indicators.atr import atr
from engine.indicators.bollinger import bollinger_bands
from engine.indicators.ma import ema, sma, wma
from engine.indicators.rsi import rsi
from tests.conftest import assert_no_lookahead_series, load_fixture, talib_available

pytestmark = pytest.mark.skipif(not talib_available(), reason="TA-Lib not installed")


@pytest.mark.parametrize(
    "compute_fn, params",
    [
        (sma, SMAParams(20)),
        (ema, EMAParams(20)),
        (wma, WMAParams(20)),
        (rsi, RSIParams(14)),
        (atr, ATRParams(14)),
        (bollinger_bands, BollingerParams(20, 2.0)),
        (adx, ADXParams(14)),
    ],
)
def test_no_lookahead(compute_fn, params):
    df = load_fixture("ohlcv_reference.csv")
    assert_no_lookahead_series(compute_fn, df, params, truncate_n=20)
