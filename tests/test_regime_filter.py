"""Unit tests for engine.regime_filter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.regime_filter import (
    apply_regime_thresholds,
    compute_regime_components,
    compute_regime_mask,
)
from tests.conftest import make_ohlcv


def _strong_uptrend(n: int = 400, *, seed: int = 0) -> pd.DataFrame:
    """Synthetic uptrend with rising volatility so ATR percentile rank is sufficient."""
    rng = np.random.default_rng(seed)
    closes = 100 + np.cumsum(rng.uniform(1.0, 3.0, n))
    noise = np.linspace(0.5, 5.0, n) * rng.uniform(0.8, 1.2, n)
    base = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(hours=4 * i) for i in range(n)],
            "open": closes,
            "high": closes + noise,
            "low": closes - noise,
            "close": closes,
            "volume": np.full(n, 1000.0),
        }
    )


class TestComputeRegimeMask:
    def test_flat_ranging_series_all_false(self) -> None:
        df = make_ohlcv(n=300, constant=True)
        mask = compute_regime_mask(df)
        assert mask.dtype == bool
        assert not mask.any()

    def test_strong_uptrend_series_true_at_end(self) -> None:
        df = _strong_uptrend(n=400)
        mask = compute_regime_mask(df)
        assert mask.iloc[-1]
        assert mask.iloc[-50:].any()

    def test_warmup_bars_false_no_nan_propagation(self) -> None:
        adx_period, ema_period, vol_lookback = 14, 50, 30
        warmup = max(adx_period, ema_period, vol_lookback)
        df = make_ohlcv(n=warmup + 50, monotonic_up=True, start_price=100.0)
        mask = compute_regime_mask(
            df,
            adx_period=adx_period,
            ema_period=ema_period,
            vol_lookback=vol_lookback,
        )
        assert mask.dtype == bool
        assert not mask.isna().any()
        assert not mask.iloc[:warmup].any()

    def test_split_api_matches_monolithic_mask(self) -> None:
        df = make_ohlcv(n=250, seed=7)
        components = compute_regime_components(df, adx_period=14, ema_period=50, vol_lookback=30)
        split = apply_regime_thresholds(components, adx_threshold=25, vol_percentile_min=0.5)
        mono = compute_regime_mask(
            df,
            adx_period=14,
            adx_threshold=25,
            ema_period=50,
            vol_lookback=30,
            vol_percentile_min=0.5,
        )
        pd.testing.assert_series_equal(split, mono)

    def test_default_warmup_first_200_bars_false(self) -> None:
        warmup = max(14, 200, 100)
        df = make_ohlcv(n=warmup + 20, monotonic_up=True, start_price=100.0)
        mask = compute_regime_mask(df)
        assert not mask.iloc[:warmup].any()
