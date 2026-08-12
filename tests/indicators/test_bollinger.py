"""Tests for Bollinger Bands."""

from __future__ import annotations

import numpy as np
import pytest

from engine.config import BollingerParams
from engine.indicators.bollinger import BOLLINGER_COLUMNS, bollinger_bands, min_bars_required
from tests.conftest import assert_no_lookahead_series, load_fixture, make_ohlcv, talib_available

pytestmark = pytest.mark.skipif(not talib_available(), reason="TA-Lib not installed")


class TestBollinger:
    def test_matches_talib(self):
        ohlcv = load_fixture("ohlcv_reference.csv")
        ref = load_fixture("talib_reference.csv")
        result = bollinger_bands(ohlcv, BollingerParams(20, 2.0))
        np.testing.assert_allclose(result["upper"].values, ref["bb_upper"].values, atol=1e-8, equal_nan=True)
        np.testing.assert_allclose(result["middle"].values, ref["bb_middle"].values, atol=1e-8, equal_nan=True)
        np.testing.assert_allclose(result["lower"].values, ref["bb_lower"].values, atol=1e-8, equal_nan=True)

    def test_columns(self):
        ohlcv = load_fixture("ohlcv_reference.csv")
        result = bollinger_bands(ohlcv, BollingerParams())
        assert list(result.columns) == BOLLINGER_COLUMNS

    def test_no_lookahead(self):
        ohlcv = load_fixture("ohlcv_reference.csv")
        assert_no_lookahead_series(bollinger_bands, ohlcv, BollingerParams(20, 2.0))

    def test_constant_price_zero_bandwidth(self):
        df = make_ohlcv(30, constant=True)
        result = bollinger_bands(df, BollingerParams(20))
        valid = result["bandwidth"].dropna()
        assert (valid == 0.0).all()

    def test_min_bars_required(self):
        assert min_bars_required(BollingerParams(20)) == 20
