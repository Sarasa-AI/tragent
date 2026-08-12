"""Batch vs incremental signal identity tests.

CRITICAL: prove that batch signal calculation on a rolling window produces
near-bit-identical output to incremental calculation (append one bar at a time).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.config import (
    MACrossParams,
    MeanReversionParams,
    TrendFilterParams,
    VolatilityGateParams,
)
from engine.signals.primitives import (
    compute_signals,
    compute_signals_incremental,
    ma_cross,
    mean_reversion_trigger,
    trend_filter,
    volatility_gate,
)
from engine.signals.window import RollingWindow, required_window_size
from tests.conftest import make_ohlcv


def _signals_equal(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    for sa, sb in zip(a, b, strict=True):
        if sa.timestamp != sb.timestamp or sa.direction != sb.direction:
            return False
        if abs(sa.strength - sb.strength) > 1e-9:
            return False
        if sa.reason != sb.reason:
            return False
        if set(sa.indicator_snapshot) != set(sb.indicator_snapshot):
            return False
        for key in sa.indicator_snapshot:
            if abs(sa.indicator_snapshot[key] - sb.indicator_snapshot[key]) > 1e-6:
                return False
    return True


def _assert_batch_matches_incremental(df: pd.DataFrame, primitive, params) -> None:
    """Append one bar at a time; incremental last-bar == batch last-bar filter."""
    window = RollingWindow.from_params(params)
    saw_signal = False

    for i in range(len(df)):
        view = window.append(df.iloc[i])
        inc = compute_signals_incremental(view, primitive, params)
        batch = compute_signals(view, primitive, params)
        batch_last = [s for s in batch if s.timestamp == df["timestamp"].iloc[i]]
        assert _signals_equal(inc, batch_last), f"mismatch at bar {i}"
        if inc:
            saw_signal = True

    assert saw_signal, "expected at least one non-empty incremental signal"


def _with_closes(closes: np.ndarray) -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    df = make_ohlcv(len(closes), constant=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df["close"] = closes
    df["open"] = closes
    df["high"] = closes + 0.5
    df["low"] = closes - 0.5
    return df


class TestBatchIncremental:
    def test_ma_cross_incremental_matches_batch(self):
        closes = np.concatenate([np.linspace(100.0, 50.0, 40), np.linspace(50.0, 120.0, 60)])
        df = _with_closes(closes)
        params = MACrossParams(fast_period=5, slow_period=20, fast_type="sma", slow_type="sma")
        _assert_batch_matches_incremental(df, ma_cross, params)

    def test_trend_filter_incremental_matches_batch(self):
        df = make_ohlcv(150, monotonic_up=True)
        params = TrendFilterParams(adx_period=14, adx_threshold=10.0)
        _assert_batch_matches_incremental(df, trend_filter, params)

    def test_mean_reversion_incremental_matches_batch(self):
        closes = np.concatenate([np.full(40, 100.0), np.linspace(100.0, 40.0, 40)])
        df = _with_closes(closes)
        params = MeanReversionParams(
            rsi_period=14,
            bb_period=20,
            rsi_oversold=40.0,
            rsi_overbought=70.0,
        )
        _assert_batch_matches_incremental(df, mean_reversion_trigger, params)

    def test_volatility_gate_incremental_matches_batch(self):
        df = make_ohlcv(200, seed=7)
        params = VolatilityGateParams(
            atr_period=14,
            percentile_lookback=50,
            low_pct=10.0,
            high_pct=90.0,
        )
        _assert_batch_matches_incremental(df, volatility_gate, params)

    def test_full_history_batch_equals_incremental_accumulation(self):
        """Accumulate incremental last-bar signals; match full-history batch last window."""
        df = make_ohlcv(120, monotonic_up=True)
        params = TrendFilterParams(adx_period=14, adx_threshold=10.0)
        window = RollingWindow.from_params(params)

        accumulated: list = []
        for i in range(len(df)):
            view = window.append(df.iloc[i])
            accumulated.extend(compute_signals_incremental(view, trend_filter, params))

        final_view = window.df
        batch_on_window = compute_signals(final_view, trend_filter, params)
        # Incremental only emits for the last bar of each view; after the window
        # is full, each bar's signal (if any) appears once in accumulated.
        # Recompute last-bar signals from successive windows of the same cap.
        rebuilt: list = []
        rw = RollingWindow.from_params(params)
        for i in range(len(df)):
            view = rw.append(df.iloc[i])
            last_ts = df["timestamp"].iloc[i]
            rebuilt.extend(s for s in compute_signals(view, trend_filter, params) if s.timestamp == last_ts)

        assert _signals_equal(accumulated, rebuilt)
        # Final window batch filtered to its last timestamp matches final incremental.
        last_ts = final_view["timestamp"].iloc[-1]
        batch_last = [s for s in batch_on_window if s.timestamp == last_ts]
        assert _signals_equal(
            compute_signals_incremental(final_view, trend_filter, params),
            batch_last,
        )

    def test_insufficient_warmup_returns_empty(self):
        df = make_ohlcv(5)
        params = MACrossParams()
        result = compute_signals_incremental(df, ma_cross, params)
        assert result == []

    def test_required_window_size(self):
        params = MACrossParams(fast_period=10, slow_period=30)
        assert required_window_size(params) == 32

    @pytest.mark.parametrize(
        "params,primitive",
        [
            (TrendFilterParams(), trend_filter),
            (MACrossParams(), ma_cross),
            (MeanReversionParams(), mean_reversion_trigger),
            (VolatilityGateParams(percentile_lookback=50), volatility_gate),
        ],
    )
    def test_required_window_covers_warmup(self, params, primitive):
        n = required_window_size(params) - 1
        df = make_ohlcv(max(n, 1), monotonic_up=True)
        assert compute_signals(df, primitive, params) == []
        assert compute_signals_incremental(df, primitive, params) == []
