"""Exact-parity tests: optimized ATR engine vs walk-signal / legacy paths."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.backtest.atr_engine import Backtester
from engine.backtest.atr_types import AtrBacktestResult, AtrTrade
from engine.indicators.atr import atr as atr_indicator
from engine.strategies.donchian_atr import DonchianAtrStrategy
from engine.strategies.ema_rsi import EmaRsiStrategy


def _ohlcv(n: int = 400, seed: int = 7, start: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 0.008, n)
    closes = start * np.cumprod(1.0 + returns)
    noise = rng.uniform(0.3, 1.5, n)
    base = pd.Timestamp("2024-01-01", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(hours=4 * i) for i in range(n)],
            "open": closes - noise * 0.15,
            "high": closes + noise,
            "low": closes - noise,
            "close": closes,
            "volume": rng.uniform(500.0, 2000.0, n),
        }
    )


def _trade_key(t: AtrTrade) -> tuple:
    return (
        pd.Timestamp(t.entry_time),
        pd.Timestamp(t.exit_time),
        t.side,
        t.entry_price,
        t.exit_price,
        t.size,
        t.pnl,
        t.pnl_pct,
        t.r_multiple,
        t.fees_paid,
        t.exit_reason,
        t.stop_distance,
    )


def assert_results_identical(a: AtrBacktestResult, b: AtrBacktestResult) -> None:
    assert len(a.trade_records) == len(b.trade_records)
    for ta, tb in zip(a.trade_records, b.trade_records, strict=True):
        assert _trade_key(ta) == _trade_key(tb), (ta, tb)
    assert len(a.equity_curve) == len(b.equity_curve)
    for ea, eb in zip(a.equity_curve, b.equity_curve, strict=True):
        assert ea == eb, (ea, eb)
    assert a.total_trades == b.total_trades
    assert a.win_rate == b.win_rate
    assert a.net_profit_pct == b.net_profit_pct
    assert a.expectancy_r == b.expectancy_r
    assert a.expectancy_pct == b.expectancy_pct
    assert a.profit_factor == b.profit_factor
    assert a.max_drawdown_pct == b.max_drawdown_pct


def _donchian(
    *,
    exit_mode: str,
    regime: bool = False,
    trail: float = 2.0,
) -> DonchianAtrStrategy:
    return DonchianAtrStrategy(
        donchian_period=10,
        atr_period=5,
        atr_mult_sl=2.0,
        rr=2.0,
        side="long_only",
        use_regime_filter=regime,
        exit_mode=exit_mode,
        atr_mult_trail=trail,
        adx_threshold=20.0,
        vol_percentile_min=0.3,
        ema_period=50,
        vol_lookback=30,
    )


def _bt(strat: DonchianAtrStrategy) -> Backtester:
    return Backtester(
        strat,
        atr_period=int(strat.atr_period),
        sl_atr_mult=float(strat.atr_mult_sl),
        tp_atr_mult=float(strat.atr_mult_sl) * float(strat.rr),
        exit_mode=strat.exit_mode,  # type: ignore[arg-type]
        atr_mult_trail=float(strat.atr_mult_trail),
    )


def _run_walk_legacy(bt: Backtester, df: pd.DataFrame) -> AtrBacktestResult:
    """Reference path: per-bar generate_signal walk + Python position loop."""
    data = bt._prepare(df)
    warmup = bt._warmup()
    atr_vals = atr_indicator(data, bt.atr_period)
    prepare = getattr(bt.strategy, "prepare", None)
    if callable(prepare):
        prepare(data)
    bt._signal_arrays = bt._walk_signal_arrays  # type: ignore[method-assign]
    return bt._run_legacy(data, atr_vals, warmup, allow_short=False)


@pytest.mark.parametrize("exit_mode", ["fixed_rr", "chandelier", "partial_tp"])
def test_donchian_optimized_matches_walk_legacy(exit_mode: str) -> None:
    df = _ohlcv(500, seed=11)
    strat = _donchian(exit_mode=exit_mode, regime=False)
    bt = _bt(strat)
    optimized = bt.run(df)

    strat_ref = _donchian(exit_mode=exit_mode, regime=False)
    bt_ref = _bt(strat_ref)
    reference = _run_walk_legacy(bt_ref, df)

    assert_results_identical(optimized, reference)
    assert optimized.total_trades > 0


@pytest.mark.parametrize("exit_mode", ["fixed_rr", "chandelier", "partial_tp"])
def test_donchian_with_regime_matches_walk_legacy(exit_mode: str) -> None:
    df = _ohlcv(600, seed=19)
    strat = _donchian(exit_mode=exit_mode, regime=True)
    bt = _bt(strat)
    optimized = bt.run(df)

    strat_ref = _donchian(exit_mode=exit_mode, regime=True)
    bt_ref = _bt(strat_ref)
    reference = _run_walk_legacy(bt_ref, df)

    assert_results_identical(optimized, reference)


def test_chandelier_fast_matches_legacy_accounting() -> None:
    """Numba chandelier path must match Python legacy trade accounting."""
    df = _ohlcv(450, seed=3)
    strat = _donchian(exit_mode="chandelier", regime=False)
    bt = _bt(strat)
    fast = bt.run(df)
    assert bt.exit_mode == "chandelier"

    strat_ref = _donchian(exit_mode="chandelier", regime=False)
    bt_ref = _bt(strat_ref)
    data = bt_ref._prepare(df)
    atr_vals = atr_indicator(data, bt_ref.atr_period)
    strat_ref.prepare(data)
    # Same vectorized signals, but Python position loop.
    legacy = bt_ref._run_legacy(data, atr_vals, bt_ref._warmup(), allow_short=False)

    assert_results_identical(fast, legacy)


def test_donchian_signal_arrays_match_generate_signal() -> None:
    df = _ohlcv(300, seed=5)
    strat = _donchian(exit_mode="fixed_rr", regime=True)
    strat.prepare(df)
    buys, sells = strat.generate_signal_arrays(df)
    for i in range(len(df)):
        sig = strat.generate_signal(df.iloc[: i + 1])
        if sig.name == "BUY":
            assert buys[i], f"missing BUY at {i}"
            assert not sells[i]
        elif sig.name == "SELL":
            assert sells[i], f"missing SELL at {i}"
            assert not buys[i]
        else:
            assert not buys[i] and not sells[i], f"spurious signal at {i}"


def test_ema_rsi_signal_arrays_match_generate_signal() -> None:
    df = _ohlcv(350, seed=9)
    strat = EmaRsiStrategy(
        fast_ema=5,
        slow_ema=12,
        rsi_period=7,
        use_regime_filter=True,
        adx_period=7,
    )
    strat.prepare(df)
    buys, sells = strat.generate_signal_arrays(df)
    for i in range(len(df)):
        sig = strat.generate_signal(df.iloc[: i + 1])
        if sig.name == "BUY":
            assert buys[i], f"missing BUY at {i}"
            assert not sells[i]
        elif sig.name == "SELL":
            assert sells[i], f"missing SELL at {i}"
            assert not buys[i]
        else:
            assert not buys[i] and not sells[i], f"spurious signal at {i}"


def test_ema_rsi_backtest_arrays_match_walk() -> None:
    df = _ohlcv(400, seed=13)
    strat = EmaRsiStrategy(fast_ema=5, slow_ema=12, rsi_period=7, use_regime_filter=False)
    bt = Backtester(
        strat,
        atr_period=5,
        sl_atr_mult=1.5,
        tp_atr_mult=3.0,
        exit_mode="fixed_rr",
    )
    optimized = bt.run(df)

    strat_ref = EmaRsiStrategy(
        fast_ema=5, slow_ema=12, rsi_period=7, use_regime_filter=False
    )
    bt_ref = Backtester(
        strat_ref,
        atr_period=5,
        sl_atr_mult=1.5,
        tp_atr_mult=3.0,
        exit_mode="fixed_rr",
    )
    reference = _run_walk_legacy(bt_ref, df)
    assert_results_identical(optimized, reference)
