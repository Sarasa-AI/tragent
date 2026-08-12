"""Tests for ATR indicator."""

from __future__ import annotations

import numpy as np
import pytest

from engine.config import ATRParams
from engine.indicators.atr import atr, atr_normalized, min_bars_required
from tests.conftest import assert_no_lookahead_series, load_fixture, make_ohlcv, talib_available

pytestmark = pytest.mark.skipif(not talib_available(), reason="TA-Lib not installed")


class TestATR:
    def test_matches_talib(self):
        ohlcv = load_fixture("ohlcv_reference.csv")
        ref = load_fixture("talib_reference.csv")
        result = atr(ohlcv, ATRParams(14))
        np.testing.assert_allclose(result.values, ref["atr_14"].values, rtol=1e-6, equal_nan=True)

    def test_no_lookahead(self):
        ohlcv = load_fixture("ohlcv_reference.csv")
        assert_no_lookahead_series(atr, ohlcv, ATRParams(14))

    def test_constant_price_zero(self):
        df = make_ohlcv(30, constant=True)
        result = atr(df, ATRParams(14))
        valid = result.dropna()
        assert (valid == 0.0).all()

    def test_normalized(self):
        ohlcv = load_fixture("ohlcv_reference.csv")
        norm = atr_normalized(ohlcv, ATRParams(14))
        base = atr(ohlcv, ATRParams(14))
        expected = base / ohlcv["close"]
        np.testing.assert_allclose(norm.values, expected.values, equal_nan=True)

    def test_min_bars_required(self):
        assert min_bars_required(ATRParams(14)) == 15
