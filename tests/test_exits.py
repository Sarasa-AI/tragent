"""Unit tests for ATR exit modes: chandelier trailing and partial TP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.backtest.atr_engine import Backtester
from engine.backtest.exits import (
    EXIT_NONE,
    EXIT_SIGNAL,
    EXIT_STOP,
    aggregate_r_multiple,
    calculate_chandelier_exit,
    chandelier_stop_long,
    chandelier_stop_short,
    partial_tp_price_long,
    partial_tp_price_short,
    warmup_numba_compilers,
)
from engine.strategies.base import BaseStrategy, Signal


class ScriptedStrategy(BaseStrategy):
    """Emit predetermined signals keyed by bar index (len(df)-1)."""

    def __init__(self, signals: dict[int, Signal], allow_short: bool = False) -> None:
        super().__init__()
        self._signals = signals
        self.allow_short = allow_short

    def warmup_bars(self) -> int:
        return 2

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        return self._signals.get(len(df) - 1, Signal.HOLD)


def _patch_atr(monkeypatch: pytest.MonkeyPatch, n: int, value: float = 10.0) -> None:
    fixed = pd.Series([np.nan, np.nan] + [value] * (n - 2))
    monkeypatch.setattr(
        "engine.backtest.atr_engine.atr_indicator",
        lambda frame, period: fixed.iloc[: len(frame)].copy(),
    )


def _patch_atr_series(monkeypatch: pytest.MonkeyPatch, values: list[float]) -> None:
    series = pd.Series(values, dtype=float)
    monkeypatch.setattr(
        "engine.backtest.atr_engine.atr_indicator",
        lambda frame, period: series.iloc[: len(frame)].copy(),
    )


class TestExitHelpers:
    def test_chandelier_stop_long_ratchets_up(self) -> None:
        # floor prevents moving down
        assert chandelier_stop_long(110.0, atr=10.0, mult=2.0, floor=85.0) == pytest.approx(
            90.0
        )
        assert chandelier_stop_long(100.0, atr=10.0, mult=2.0, floor=85.0) == pytest.approx(
            85.0
        )

    def test_chandelier_stop_short_ratchets_down(self) -> None:
        assert chandelier_stop_short(90.0, atr=10.0, mult=2.0, ceiling=115.0) == pytest.approx(
            110.0
        )
        assert chandelier_stop_short(100.0, atr=10.0, mult=2.0, ceiling=115.0) == pytest.approx(
            115.0
        )

    def test_partial_tp_prices_rr1(self) -> None:
        assert partial_tp_price_long(100.0, 10.0) == pytest.approx(110.0)
        assert partial_tp_price_short(100.0, 10.0) == pytest.approx(90.0)

    def test_aggregate_r_multiple(self) -> None:
        assert aggregate_r_multiple(500.0, 10.0, 100.0) == pytest.approx(0.5)
        assert aggregate_r_multiple(0.0, 0.0, 100.0) == pytest.approx(0.0)


class TestCalculateChandelierExitNumba:
    """Direct unit tests for the @njit chandelier kernel."""

    def test_warmup_numba_compilers(self) -> None:
        warmup_numba_compilers()  # must not raise; compiles both is_long paths
        warmup_numba_compilers()  # second call is a no-op hit on cached LLVM

    def test_long_ratchets_and_stops(self) -> None:
        # Prefill bar 0 so entry bar 1 can use lagged ATR[0].
        # Entry high=105 → stop=85; rise to 115 → stop=95; crash hits 95.
        highs = np.array([100.0, 105.0, 110.0, 115.0, 114.5], dtype=np.float64)
        lows = np.array([99.0, 99.5, 103.0, 108.0, 94.0], dtype=np.float64)
        closes = np.array([100.0, 104.0, 109.0, 114.0, 95.0], dtype=np.float64)
        atrs = np.array([10.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float64)
        entries = np.array([False, True, False, False, False], dtype=np.bool_)
        signal_exits = np.zeros(5, dtype=np.bool_)

        exits, prices, reasons = calculate_chandelier_exit(
            highs, lows, closes, atrs, entries, signal_exits, True, 2.0
        )
        assert not exits[1]
        assert not exits[2]
        assert not exits[3]
        assert exits[4]
        assert reasons[4] == EXIT_STOP
        assert prices[4] == pytest.approx(95.0)
        assert reasons[1] == EXIT_NONE

    def test_ignores_entry_while_in_position(self) -> None:
        highs = np.array([100.0, 105.0, 110.0, 112.0], dtype=np.float64)
        lows = np.array([99.0, 100.0, 104.0, 106.0], dtype=np.float64)
        closes = np.array([100.0, 104.0, 109.0, 111.0], dtype=np.float64)
        atrs = np.full(4, 10.0, dtype=np.float64)
        entries = np.array([False, True, True, False], dtype=np.bool_)
        signal_exits = np.zeros(4, dtype=np.bool_)

        exits, _, reasons = calculate_chandelier_exit(
            highs, lows, closes, atrs, entries, signal_exits, True, 2.0
        )
        assert not exits.any()
        assert (reasons == EXIT_NONE).all()

    def test_nan_atr_skips_trail_update(self) -> None:
        # Prefill ATR[0]=10. Enter bar1 using ATR[0], mult=1 → stop=90.
        # Bar2 trail ATR=ATR[1]=NaN keeps stop. Bar3 ATR[2]=10, HH=110 →
        # stop=100; low 89 hits.
        highs = np.array([100.0, 100.0, 110.0, 110.0], dtype=np.float64)
        lows = np.array([99.0, 99.0, 100.0, 89.0], dtype=np.float64)
        closes = np.array([100.0, 100.0, 105.0, 90.0], dtype=np.float64)
        atrs = np.array([10.0, np.nan, 10.0, 10.0], dtype=np.float64)
        entries = np.array([False, True, False, False], dtype=np.bool_)
        signal_exits = np.zeros(4, dtype=np.bool_)

        exits, prices, reasons = calculate_chandelier_exit(
            highs, lows, closes, atrs, entries, signal_exits, True, 1.0
        )
        assert not exits[2]
        assert exits[3]
        assert reasons[3] == EXIT_STOP
        assert prices[3] == pytest.approx(100.0)

    def test_signal_exit_reason(self) -> None:
        highs = np.array([100.0, 105.0, 110.0, 112.0], dtype=np.float64)
        lows = np.array([99.0, 100.0, 104.0, 106.0], dtype=np.float64)
        closes = np.array([100.0, 104.0, 109.0, 111.0], dtype=np.float64)
        atrs = np.full(4, 10.0, dtype=np.float64)
        entries = np.array([False, True, False, False], dtype=np.bool_)
        signal_exits = np.array([False, False, False, True], dtype=np.bool_)

        exits, prices, reasons = calculate_chandelier_exit(
            highs, lows, closes, atrs, entries, signal_exits, True, 2.0
        )
        assert exits[3]
        assert reasons[3] == EXIT_SIGNAL
        assert np.isnan(prices[3])

    def test_short_stop(self) -> None:
        highs = np.array([100.0, 101.0, 99.0, 98.0, 105.0], dtype=np.float64)
        lows = np.array([99.0, 95.0, 90.0, 85.0, 84.0], dtype=np.float64)
        closes = np.array([100.0, 96.0, 91.0, 86.0, 100.0], dtype=np.float64)
        atrs = np.full(5, 10.0, dtype=np.float64)
        entries = np.array([False, True, False, False, False], dtype=np.bool_)
        signal_exits = np.zeros(5, dtype=np.bool_)

        exits, prices, reasons = calculate_chandelier_exit(
            highs, lows, closes, atrs, entries, signal_exits, False, 2.0
        )
        # Entry LL=95 → stop=115; LL→85 → stop=105; bar4 LL=84 → stop=104, high hits.
        assert exits[4]
        assert reasons[4] == EXIT_STOP
        assert prices[4] == pytest.approx(104.0)

    def test_trail_uses_lagged_atr_not_same_bar(self) -> None:
        """Trail distance on bar i uses ATR[i-1], ignoring a spiked ATR[i]."""
        # Flat ATR=10 except bar 2 spike to 50. Entry bar 1.
        # Bar 2 high=120: with lag ATR=10 → stop=100; same-bar ATR=50 → stop=20.
        # Low=99 hits lag stop 100 but would miss same-bar stop 20.
        highs = np.array([100.0, 105.0, 120.0], dtype=np.float64)
        lows = np.array([99.0, 100.0, 99.0], dtype=np.float64)
        closes = np.array([100.0, 104.0, 100.0], dtype=np.float64)
        atrs = np.array([10.0, 10.0, 50.0], dtype=np.float64)
        entries = np.array([False, True, False], dtype=np.bool_)
        signal_exits = np.zeros(3, dtype=np.bool_)

        exits, prices, reasons = calculate_chandelier_exit(
            highs, lows, closes, atrs, entries, signal_exits, True, 2.0
        )
        assert exits[2]
        assert reasons[2] == EXIT_STOP
        # Highest high 120 with lagged ATR 10, mult 2 → stop 100
        assert prices[2] == pytest.approx(100.0)

    def test_truncation_invariance(self) -> None:
        """Kernel results through T-1 must match when future bars are dropped."""
        n = 12
        rng = np.random.default_rng(0)
        highs = 100.0 + rng.random(n) * 10.0
        lows = highs - (1.0 + rng.random(n) * 3.0)
        closes = lows + (highs - lows) * rng.random(n)
        atrs = 5.0 + rng.random(n) * 5.0
        entries = np.zeros(n, dtype=np.bool_)
        entries[2] = True
        signal_exits = np.zeros(n, dtype=np.bool_)

        full_exits, full_prices, full_reasons = calculate_chandelier_exit(
            highs, lows, closes, atrs, entries, signal_exits, True, 2.0
        )
        T = 8
        trunc_exits, trunc_prices, trunc_reasons = calculate_chandelier_exit(
            highs[:T],
            lows[:T],
            closes[:T],
            atrs[:T],
            entries[:T],
            signal_exits[:T],
            True,
            2.0,
        )
        np.testing.assert_array_equal(full_exits[:T], trunc_exits)
        np.testing.assert_array_equal(full_reasons[:T], trunc_reasons)
        np.testing.assert_allclose(full_prices[:T], trunc_prices, equal_nan=True)


class TestChandelierExit:
    def test_chandelier_trails_on_rise_and_stops_on_reversal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Long entry → rising highs ratchet stop up → reversal hits trailing stop.

        ATR=10, atr_mult_trail=2.0 → trail distance = 20.
        Entry at open=100 on bar 6; highs climb then reverse through stop.
        """
        base = pd.Timestamp("2024-01-01", tz="UTC")
        # bars 0..5 flat, bar 6 entry open=100
        # After entry: highs 105, 110, 115 → stop = high - 20
        # Then crash so low hits prior chandelier stop.
        rows = []
        for i in range(6):
            rows.append((100.0, 101.0, 99.0, 100.0))
        # entry bar (i=6): open 100, high 105
        rows.append((100.0, 105.0, 99.5, 104.0))
        # rising
        rows.append((104.0, 110.0, 103.0, 109.0))  # trail stop → 90
        rows.append((109.0, 115.0, 108.0, 114.0))  # trail stop → 95
        # reversal: low punches through stop 95
        rows.append((114.0, 114.5, 94.0, 95.0))
        # pad
        rows.append((95.0, 96.0, 94.0, 95.0))

        n = len(rows)
        df = pd.DataFrame(
            {
                "timestamp": [base + pd.Timedelta(hours=i) for i in range(n)],
                "open": [r[0] for r in rows],
                "high": [r[1] for r in rows],
                "low": [r[2] for r in rows],
                "close": [r[3] for r in rows],
                "volume": [1000.0] * n,
            }
        )
        _patch_atr(monkeypatch, n, value=10.0)

        # BUY at bar 5 → fill at bar 6 open
        bt = Backtester(
            ScriptedStrategy({5: Signal.BUY}),
            initial_balance=10_000.0,
            fee_pct=0.0,
            slippage_pct=0.0,
            risk_per_trade_pct=1.0,
            atr_period=2,
            sl_atr_mult=1.0,
            tp_atr_mult=3.0,
            exit_mode="chandelier",
            atr_mult_trail=2.0,
        )
        result = bt.run(df)
        assert result.total_trades == 1
        trade = result.trade_records[0]
        assert trade.exit_reason == "stop"
        assert result.exit_mode == "chandelier"
        # Highest high before reversal bar was 115 → stop = 115 - 20 = 95
        assert trade.exit_price == pytest.approx(95.0)
        assert trade.entry_price == pytest.approx(100.0)
        assert trade.pnl < 0.0  # stopped below entry

    def test_engine_trail_ignores_same_bar_atr_spike(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Backtester chandelier stop on bar i uses ATR[i-1], not spiked ATR[i]."""
        base = pd.Timestamp("2024-01-01", tz="UTC")
        rows = []
        for _ in range(6):
            rows.append((100.0, 101.0, 99.0, 100.0))
        # entry bar 6
        rows.append((100.0, 105.0, 99.5, 104.0))
        # bar 7: spike ATR; high=120 → lag stop=100 (ATR10*2); same-bar would be 20
        rows.append((104.0, 120.0, 99.0, 100.0))
        rows.append((100.0, 101.0, 99.0, 100.0))

        n = len(rows)
        df = pd.DataFrame(
            {
                "timestamp": [base + pd.Timedelta(hours=i) for i in range(n)],
                "open": [r[0] for r in rows],
                "high": [r[1] for r in rows],
                "low": [r[2] for r in rows],
                "close": [r[3] for r in rows],
                "volume": [1000.0] * n,
            }
        )
        # ATR valid from bar 2; bar 7 spiked to 50; all else 10
        atr_vals = [np.nan, np.nan] + [10.0] * (n - 2)
        atr_vals[7] = 50.0
        _patch_atr_series(monkeypatch, atr_vals)

        bt = Backtester(
            ScriptedStrategy({5: Signal.BUY}),
            initial_balance=10_000.0,
            fee_pct=0.0,
            slippage_pct=0.0,
            risk_per_trade_pct=1.0,
            atr_period=2,
            sl_atr_mult=1.0,
            tp_atr_mult=3.0,
            exit_mode="chandelier",
            atr_mult_trail=2.0,
        )
        result = bt.run(df)
        assert result.total_trades == 1
        trade = result.trade_records[0]
        assert trade.exit_reason == "stop"
        assert trade.exit_price == pytest.approx(100.0)


class TestPartialTpExit:
    def test_partial_tp_closes_half_moves_be_and_trails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Hit RR=1.0 partial → then trail remainder; final exit via chandelier stop.
        """
        base = pd.Timestamp("2024-01-01", tz="UTC")
        rows = []
        for i in range(6):
            rows.append((100.0, 101.0, 99.0, 100.0))
        # entry bar 6
        rows.append((100.0, 101.0, 99.0, 100.5))
        # bar 7: hit partial TP at 110; keep low above post-partial trail stop
        # After partial: high=111 → trail stop = max(BE=100, 111-10)=101 → low must > 101
        rows.append((100.5, 111.0, 105.0, 110.5))
        # bar 8: continue up — trail ratchets to 120-10=110; low stays above
        rows.append((110.5, 120.0, 111.0, 119.0))
        # bar 9: reverse into chandelier stop at 110
        rows.append((119.0, 119.5, 109.0, 110.0))
        rows.append((110.0, 111.0, 109.0, 110.0))

        n = len(rows)
        df = pd.DataFrame(
            {
                "timestamp": [base + pd.Timedelta(hours=i) for i in range(n)],
                "open": [r[0] for r in rows],
                "high": [r[1] for r in rows],
                "low": [r[2] for r in rows],
                "close": [r[3] for r in rows],
                "volume": [1000.0] * n,
            }
        )
        _patch_atr(monkeypatch, n, value=10.0)

        bt = Backtester(
            ScriptedStrategy({5: Signal.BUY}),
            initial_balance=10_000.0,
            fee_pct=0.0,
            slippage_pct=0.0,
            risk_per_trade_pct=10.0,  # size = 1000/10 = 100
            atr_period=2,
            sl_atr_mult=1.0,
            tp_atr_mult=3.0,
            exit_mode="partial_tp",
            atr_mult_trail=1.0,
        )
        result = bt.run(df)
        assert result.total_trades == 1
        trade = result.trade_records[0]
        assert trade.size == pytest.approx(100.0)
        assert trade.exit_reason == "stop"
        # Partial +500 at 110 on 50 units; remainder trails then stops ~110
        # After bar 8 high=120 → stop = max(BE=100, 120-10)=110
        # Exit at 110 on remaining 50 → +500 final leg → total pnl = 1000
        assert trade.exit_price == pytest.approx(110.0)
        assert trade.pnl == pytest.approx(1000.0)
        assert trade.r_multiple == pytest.approx(1.0)

    def test_partial_tp_be_stop_net_profit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        Hand-compute: entry 100, stop_distance 10, size 100, fees=0.
        Partial at 110 → +500 on 50; final BE stop at 100 → 0 on 50.
        Net pnl=500, r_multiple=0.5, size=100 (initial).
        """
        base = pd.Timestamp("2024-01-01", tz="UTC")
        rows = []
        for i in range(6):
            rows.append((100.0, 101.0, 99.0, 100.0))
        # entry
        rows.append((100.0, 101.0, 99.0, 100.5))
        # hit partial TP 110; high doesn't go much further
        rows.append((100.5, 110.0, 100.0, 109.0))
        # reverse to BE (entry=100). Wide trail so chandelier stays below BE floor.
        # highest_high≈110, atr_mult_trail=3 → 110-30=80 < BE → stop stays 100
        rows.append((109.0, 109.5, 99.5, 100.0))
        rows.append((100.0, 101.0, 99.0, 100.0))

        n = len(rows)
        df = pd.DataFrame(
            {
                "timestamp": [base + pd.Timedelta(hours=i) for i in range(n)],
                "open": [r[0] for r in rows],
                "high": [r[1] for r in rows],
                "low": [r[2] for r in rows],
                "close": [r[3] for r in rows],
                "volume": [1000.0] * n,
            }
        )
        _patch_atr(monkeypatch, n, value=10.0)

        bt = Backtester(
            ScriptedStrategy({5: Signal.BUY}),
            initial_balance=10_000.0,
            fee_pct=0.0,
            slippage_pct=0.0,
            risk_per_trade_pct=10.0,  # size = 100
            atr_period=2,
            sl_atr_mult=1.0,
            tp_atr_mult=3.0,
            exit_mode="partial_tp",
            atr_mult_trail=3.0,
        )
        result = bt.run(df)
        assert result.total_trades == 1
        trade = result.trade_records[0]
        assert trade.size == pytest.approx(100.0)
        assert trade.exit_reason == "stop"
        assert trade.exit_price == pytest.approx(100.0)
        assert trade.pnl == pytest.approx(500.0)
        assert trade.r_multiple == pytest.approx(0.5)
        assert trade.stop_distance == pytest.approx(10.0)


class TestFixedRrBackwardCompat:
    def test_fixed_rr_target_hit_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default exit_mode=fixed_rr still hits target with exit_reason=target."""
        from tests.test_atr_backtest import _trending_ohlcv

        df = _trending_ohlcv(25, start=100.0, step=5.0)
        strat = ScriptedStrategy({5: Signal.BUY})
        bt = Backtester(
            strat,
            initial_balance=10_000.0,
            fee_pct=0.0,
            slippage_pct=0.0,
            risk_per_trade_pct=1.0,
            atr_period=2,
            sl_atr_mult=1.0,
            tp_atr_mult=1.0,
            exit_mode="fixed_rr",
        )
        _patch_atr(monkeypatch, len(df), value=1.0)
        result = bt.run(df)
        assert result.total_trades >= 1
        assert result.trade_records[0].exit_reason == "target"
        assert result.exit_mode == "fixed_rr"
        assert result.atr_mult_trail is None

    def test_invalid_exit_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="exit_mode"):
            Backtester(ScriptedStrategy({}), exit_mode="bogus")  # type: ignore[arg-type]
