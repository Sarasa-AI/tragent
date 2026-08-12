"""Tests for moving average indicators."""

from __future__ import annotations

import numpy as np
import pytest

from engine.config import EMAParams, SMAParams, WMAParams
from engine.indicators.ma import ema, min_bars_required, sma, wma
from tests.conftest import assert_no_lookahead_series, load_fixture, make_ohlcv, talib_available

pytestmark = pytest.mark.skipif(not talib_available(), reason="TA-Lib not installed")


@pytest.fixture
def ref():
    return load_fixture("talib_reference.csv")


@pytest.fixture
def ohlcv():
    return load_fixture("ohlcv_reference.csv")


class TestMAGolden:
    def test_sma_matches_talib(self, ohlcv, ref):
        result = sma(ohlcv, SMAParams(period=20))
        np.testing.assert_allclose(
            result.values,
            ref["sma_20"].values,
            atol=1e-8,
            equal_nan=True,
        )

    def test_ema_matches_talib(self, ohlcv, ref):
        result = ema(ohlcv, EMAParams(period=20))
        np.testing.assert_allclose(
            result.values,
            ref["ema_20"].values,
            atol=1e-8,
            equal_nan=True,
        )

    def test_wma_matches_talib(self, ohlcv, ref):
        result = wma(ohlcv, WMAParams(period=20))
        np.testing.assert_allclose(
            result.values,
            ref["wma_20"].values,
            atol=1e-8,
            equal_nan=True,
        )


class TestMALookahead:
    def test_sma_no_lookahead(self, ohlcv):
        assert_no_lookahead_series(sma, ohlcv, SMAParams(period=20))

    def test_ema_no_lookahead(self, ohlcv):
        assert_no_lookahead_series(ema, ohlcv, EMAParams(period=20))

    def test_wma_no_lookahead(self, ohlcv):
        assert_no_lookahead_series(wma, ohlcv, WMAParams(period=20))


class TestMAEdgeCases:
    def test_empty_df(self):
        import pandas as pd

        df = pd.DataFrame(columns=["open", "high", "low", "close"])
        result = sma(df, SMAParams(period=5))
        assert len(result) == 0

    def test_shorter_than_period(self):
        df = make_ohlcv(5)
        result = sma(df, SMAParams(period=20))
        assert result.isna().all()

    def test_min_bars_required(self):
        assert min_bars_required(SMAParams(period=20)) == 20
