"""Tests for ADX indicator."""

from __future__ import annotations

import numpy as np
import pytest

from engine.config import ADXParams
from engine.indicators.adx import ADX_COLUMNS, adx, min_bars_required
from tests.conftest import assert_no_lookahead_series, load_fixture, make_ohlcv, talib_available

pytestmark = pytest.mark.skipif(not talib_available(), reason="TA-Lib not installed")


class TestADX:
    def test_matches_talib(self):
        ohlcv = load_fixture("ohlcv_reference.csv")
        ref = load_fixture("talib_reference.csv")
        result = adx(ohlcv, ADXParams(14))
        np.testing.assert_allclose(result["adx"].values, ref["adx_14"].values, rtol=1e-6, equal_nan=True)
        np.testing.assert_allclose(result["plus_di"].values, ref["plus_di_14"].values, rtol=1e-6, equal_nan=True)
        np.testing.assert_allclose(result["minus_di"].values, ref["minus_di_14"].values, rtol=1e-6, equal_nan=True)

    def test_columns(self):
        ohlcv = load_fixture("ohlcv_reference.csv")
        result = adx(ohlcv, ADXParams(14))
        assert list(result.columns) == ADX_COLUMNS

    def test_no_lookahead(self):
        ohlcv = load_fixture("ohlcv_reference.csv")
        assert_no_lookahead_series(adx, ohlcv, ADXParams(14))

    def test_monotonic_up_plus_di_gt_minus_di(self):
        df = make_ohlcv(60, monotonic_up=True)
        result = adx(df, ADXParams(14))
        valid = result.dropna()
        assert (valid["plus_di"] > valid["minus_di"]).all()

    def test_min_bars_required(self):
        assert min_bars_required(ADXParams(14)) == 28
