"""Regime detection hysteresis and state persistence tests."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from engine.config import RegimeParams
from engine.regime import MarketRegime, RegimeState, detect_regime


class TestHysteresis:
    def test_oscillating_adx_sequence(self):
        adx = pd.Series([15.0, 22.0, 26.0, 24.0, 21.0, 18.0])
        params = RegimeParams()
        regimes = detect_regime(adx, params)

        expected = [
            MarketRegime.MEAN_REVERSION,
            MarketRegime.MEAN_REVERSION,
            MarketRegime.TREND,
            MarketRegime.TREND,
            MarketRegime.TREND,
            MarketRegime.MEAN_REVERSION,
        ]
        assert regimes.tolist() == expected

    def test_boundary_keeps_previous(self):
        # Start TREND; 25 and 20 are inclusive band -> keep previous
        params = RegimeParams(initial_regime="TREND")
        state = RegimeState(params)
        assert state.update(25.0) is MarketRegime.TREND
        assert state.update(20.0) is MarketRegime.TREND

        state.reset()
        state = RegimeState(RegimeParams(initial_regime="MEAN_REVERSION"))
        assert state.update(20.0) is MarketRegime.MEAN_REVERSION
        assert state.update(25.0) is MarketRegime.MEAN_REVERSION

    def test_just_outside_boundaries_switch(self):
        state = RegimeState(RegimeParams(initial_regime="MEAN_REVERSION"))
        assert state.update(25.01) is MarketRegime.TREND
        assert state.update(19.99) is MarketRegime.MEAN_REVERSION

    def test_nan_keeps_previous(self):
        state = RegimeState(RegimeParams(initial_regime="MEAN_REVERSION"))
        assert state.update(30.0) is MarketRegime.TREND
        assert state.update(float("nan")) is MarketRegime.TREND
        assert state.update(math.nan) is MarketRegime.TREND

        regimes = detect_regime(pd.Series([30.0, float("nan"), 22.0]), RegimeParams())
        assert regimes.tolist() == [
            MarketRegime.TREND,
            MarketRegime.TREND,
            MarketRegime.TREND,
        ]


class TestStatePersistence:
    def test_batch_matches_incremental_updates(self):
        adx = pd.Series([15.0, 22.0, 26.0, 24.0, 21.0, 18.0, 27.0, 23.0, 10.0])
        params = RegimeParams()
        batch = detect_regime(adx, params)

        state = RegimeState(params)
        incremental = [state.update(float(v)) for v in adx]
        assert incremental == batch.tolist()

    def test_reset_restores_initial(self):
        params = RegimeParams(initial_regime="MEAN_REVERSION")
        state = RegimeState(params)
        state.update(40.0)
        assert state.current is MarketRegime.TREND
        state.reset()
        assert state.current is MarketRegime.MEAN_REVERSION


class TestRegimeParams:
    def test_invalid_threshold_order(self):
        with pytest.raises(ValueError, match="mean_reversion_threshold"):
            RegimeParams(trend_threshold=15.0, mean_reversion_threshold=20.0)

    def test_invalid_initial_regime(self):
        with pytest.raises(ValueError, match="initial_regime"):
            RegimeParams(initial_regime="SIDEWAYS")  # type: ignore[arg-type]

    def test_invalid_adx_period(self):
        with pytest.raises(ValueError, match="adx_period"):
            RegimeParams(adx_period=0)

    def test_negative_thresholds(self):
        with pytest.raises(ValueError, match="trend_threshold"):
            RegimeParams(trend_threshold=-1.0)
        with pytest.raises(ValueError, match="mean_reversion_threshold"):
            RegimeParams(mean_reversion_threshold=-0.1, trend_threshold=25.0)
