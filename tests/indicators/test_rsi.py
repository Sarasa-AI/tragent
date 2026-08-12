"""Tests for RSI indicator."""

from __future__ import annotations

import numpy as np
import pytest

from engine.config import RSIParams
from engine.indicators.rsi import min_bars_required, rsi
from tests.conftest import assert_no_lookahead_series, load_fixture, make_ohlcv, talib_available

pytestmark = pytest.mark.skipif(not talib_available(), reason="TA-Lib not installed")


class TestRSI:
    def test_matches_talib(self):
        ohlcv = load_fixture("ohlcv_reference.csv")
        ref = load_fixture("talib_reference.csv")
        result = rsi(ohlcv, RSIParams(14))
        np.testing.assert_allclose(result.values, ref["rsi_14"].values, rtol=1e-6, equal_nan=True)

    def test_no_lookahead(self):
        ohlcv = load_fixture("ohlcv_reference.csv")
        assert_no_lookahead_series(rsi, ohlcv, RSIParams(14))

    def test_constant_price_nan(self):
        df = make_ohlcv(30, constant=True)
        result = rsi(df, RSIParams(14))
        valid = result.dropna()
        assert valid.empty or valid.isna().all()

    def test_monotonic_up_approaches_100(self):
        df = make_ohlcv(50, monotonic_up=True)
        result = rsi(df, RSIParams(14))
        assert float(result.iloc[-1]) == pytest.approx(100.0, abs=1e-6)

    def test_min_bars_required(self):
        assert min_bars_required(RSIParams(14)) == 15
