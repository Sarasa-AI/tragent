"""Tests for Wilder smoothing kernel."""

from __future__ import annotations

import numpy as np
import pytest

from engine.indicators.base import wilder_smooth, wilder_smooth_vectorized
from tests.conftest import load_fixture, talib_available

pytestmark = pytest.mark.skipif(not talib_available(), reason="TA-Lib not installed")


class TestWilderSmooth:
    def test_vectorized_matches_explicit(self):
        rng = np.random.default_rng(0)
        series = __import__("pandas").Series(rng.normal(0, 1, 100))
        explicit = wilder_smooth(series, 14)
        vectorized = wilder_smooth_vectorized(series, 14)
        np.testing.assert_allclose(explicit.values, vectorized.values, equal_nan=True)

    def test_atr_wilder_matches_talib(self):

        from engine.config import ATRParams
        from engine.indicators.atr import atr

        ohlcv = load_fixture("ohlcv_reference.csv")
        ref = load_fixture("talib_reference.csv")
        result = atr(ohlcv, ATRParams(14))
        np.testing.assert_allclose(
            result.values,
            ref["atr_14"].values,
            rtol=1e-6,
            equal_nan=True,
        )

    def test_rsi_wilder_matches_talib(self):

        from engine.config import RSIParams
        from engine.indicators.rsi import rsi

        ohlcv = load_fixture("ohlcv_reference.csv")
        ref = load_fixture("talib_reference.csv")
        result = rsi(ohlcv, RSIParams(14))
        np.testing.assert_allclose(
            result.values,
            ref["rsi_14"].values,
            rtol=1e-6,
            equal_nan=True,
        )
