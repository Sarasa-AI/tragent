"""Tests for ATR-risk Backtester and additive metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from engine.backtest.atr_engine import Backtester
from engine.backtest.metrics import (
    annualized_sharpe_ratio,
    expectancy_pct,
    expectancy_r,
    max_drawdown_pct,
    periods_per_year_from_timestamps,
    profit_factor_from_pnls,
    sortino_ratio,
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


def _trending_ohlcv(n: int = 40, start: float = 100.0, step: float = 1.0) -> pd.DataFrame:
    """Deterministic uptrend with fixed range (ATR ≈ constant)."""
    base = pd.Timestamp("2024-01-01", tz="UTC")
    closes = start + np.arange(n, dtype=float) * step
    # Constant true range ≈ 2 so Wilder ATR settles near 2.
    return pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(hours=i) for i in range(n)],
            "open": closes - 0.1,
            "high": closes + 1.0,
            "low": closes - 1.0,
            "close": closes,
            "volume": np.full(n, 1000.0),
        }
    )


class TestAntiLookahead:
    def test_signal_identical_with_future_bars_appended(self) -> None:
        df = _trending_ohlcv(30)
        i = 20
        truncated = df.iloc[: i + 1].copy()
        with_future = pd.concat([truncated, df.iloc[i + 1 :]], ignore_index=True)

        # Strategy that would look ahead if it used full frame incorrectly —
        # our ScriptedStrategy keys on len(df)-1, so we use EmaRsi with mocks
        # OR a strategy that only looks at last close vs prior.
        class CloseSlopeStrategy(BaseStrategy):
            def generate_signal(self, frame: pd.DataFrame) -> Signal:
                if len(frame) < 2:
                    return Signal.HOLD
                if float(frame["close"].iloc[-1]) > float(frame["close"].iloc[-2]):
                    return Signal.BUY
                return Signal.HOLD

        strat = CloseSlopeStrategy()
        a = strat.generate_signal(truncated)
        b = strat.generate_signal(with_future.iloc[: i + 1])
        assert a is b
        # And Backtester always passes sliced frames — verify via spy.
        seen_lens: list[int] = []

        class Spy(BaseStrategy):
            def warmup_bars(self) -> int:
                return 3

            def generate_signal(self, frame: pd.DataFrame) -> Signal:
                seen_lens.append(len(frame))
                # If future leaked, last close would jump when i is small
                assert float(frame["close"].iloc[-1]) == float(df["close"].iloc[len(frame) - 1])
                return Signal.HOLD

        Backtester(Spy(), atr_period=2, use_atr_stops=True).run(df)
        assert seen_lens
        assert all(seen_lens[j] == seen_lens[0] + j for j in range(len(seen_lens))) or max(
            seen_lens
        ) <= len(df) - 1


class TestTradeLifecycle:
    def test_entry_slippage_stop_target_fees(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Build short series; force ATR to a known value.
        df = _trending_ohlcv(20, start=100.0, step=0.5)
        # BUY at bar index 5 → fill at bar 6 open
        strat = ScriptedStrategy({5: Signal.BUY})
        bt = Backtester(
            strat,
            initial_balance=10_000.0,
            fee_pct=0.001,
            slippage_pct=0.001,
            risk_per_trade_pct=1.0,
            atr_period=2,
            sl_atr_mult=1.5,
            tp_atr_mult=3.0,
            use_atr_stops=True,
        )

        fixed_atr = pd.Series([np.nan, np.nan] + [2.0] * (len(df) - 2))
        monkeypatch.setattr(
            "engine.backtest.atr_engine.atr_indicator",
            lambda frame, period: fixed_atr.iloc[: len(frame)].copy(),
        )

        result = bt.run(df)
        assert result.total_trades >= 1
        trade = result.trade_records[0]

        entry_bar = df.iloc[6]
        expected_entry = float(entry_bar["open"]) * (1.0 + 0.001)
        assert trade.entry_price == pytest.approx(expected_entry)
        stop_distance = 2.0 * 1.5
        assert trade.stop_distance == pytest.approx(stop_distance)
        expected_size = (10_000.0 * 0.01) / stop_distance
        # May be capped by cash — with 10k should fit
        assert trade.size == pytest.approx(expected_size, rel=1e-6)
        assert trade.fees_paid > 0.0
        assert trade.exit_reason in {"stop", "target", "signal"}

    def test_target_hit_exit_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Strong uptrend so target is hit before stop.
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
            tp_atr_mult=1.0,  # tight target = 1R
            use_atr_stops=True,
        )
        fixed_atr = pd.Series([np.nan, np.nan] + [1.0] * (len(df) - 2))
        monkeypatch.setattr(
            "engine.backtest.atr_engine.atr_indicator",
            lambda frame, period: fixed_atr.iloc[: len(frame)].copy(),
        )
        result = bt.run(df)
        assert result.total_trades >= 1
        assert result.trade_records[0].exit_reason == "target"

    def test_signal_exit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        df = _trending_ohlcv(20, start=100.0, step=0.1)
        # BUY at 5, SELL at 8 → exit at open of 9
        strat = ScriptedStrategy({5: Signal.BUY, 8: Signal.SELL})
        bt = Backtester(
            strat,
            initial_balance=10_000.0,
            fee_pct=0.0,
            slippage_pct=0.001,
            atr_period=2,
            sl_atr_mult=10.0,  # wide stops so signal exits first
            tp_atr_mult=10.0,
        )
        fixed_atr = pd.Series([np.nan, np.nan] + [1.0] * (len(df) - 2))
        monkeypatch.setattr(
            "engine.backtest.atr_engine.atr_indicator",
            lambda frame, period: fixed_atr.iloc[: len(frame)].copy(),
        )
        result = bt.run(df)
        assert result.total_trades == 1
        trade = result.trade_records[0]
        assert trade.exit_reason == "signal"
        expected_exit = float(df.iloc[9]["open"]) * (1.0 - 0.001)
        assert trade.exit_price == pytest.approx(expected_exit)


class TestMetricsMath:
    def test_hand_computed_sharpe_sortino_mdd_pf_expectancy(self) -> None:
        # Equity curve (hourly): 100, 110, 105, 100, 120
        # Returns: +0.10, -0.04545..., -0.04762..., +0.20
        equity = [100.0, 110.0, 105.0, 100.0, 120.0]
        ts = pd.date_range("2024-01-01", periods=5, freq="1h", tz="UTC")
        rets = pd.Series(equity, dtype=float).pct_change().dropna()

        # periods_per_year for 1h: (365*24*3600)/3600 = 365*24 = 8760
        assert periods_per_year_from_timestamps(ts) == pytest.approx(8760.0)

        mean_r = float(rets.mean())
        std_r = float(rets.std(ddof=0))
        expected_sharpe = (mean_r / std_r) * math.sqrt(8760.0)
        assert annualized_sharpe_ratio(rets, ts) == pytest.approx(expected_sharpe)

        downside = rets[rets < 0.0]
        down_std = float(downside.std(ddof=0))
        expected_sortino = (mean_r / down_std) * math.sqrt(8760.0)
        assert sortino_ratio(rets, ts) == pytest.approx(expected_sortino)

        # MDD: peak 110 → trough 100 = 100/110 - 1 → ~9.09%
        assert max_drawdown_pct(equity) == pytest.approx((1.0 - 100.0 / 110.0) * 100.0)

        # Trades: +2%, -1%, +3% → expectancy_pct = (2-1+3)/3 = 1.333...
        assert expectancy_pct([2.0, -1.0, 3.0]) == pytest.approx(4.0 / 3.0)
        assert expectancy_r([1.0, -0.5, 2.0]) == pytest.approx(2.5 / 3.0)

        # Profit factor: wins 5+3=8, loss 2 → 4.0
        assert profit_factor_from_pnls([5.0, -2.0, 3.0]) == pytest.approx(4.0)

    def test_profit_factor_all_losing_no_raise(self) -> None:
        assert profit_factor_from_pnls([-1.0, -2.0, -0.5]) == pytest.approx(0.0)

    def test_profit_factor_all_winning_is_inf(self) -> None:
        assert math.isinf(profit_factor_from_pnls([1.0, 2.0]))


class TestBacktesterEdges:
    def test_empty_result_on_short_df(self) -> None:
        df = _trending_ohlcv(3)
        result = Backtester(ScriptedStrategy({}), atr_period=2).run(df)
        assert result.total_trades == 0
        assert result.equity_curve == [10000.0]

    def test_stop_hit_exit_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Flat then crash so stop is hit.
        base = pd.Timestamp("2024-01-01", tz="UTC")
        closes = [100.0] * 10 + [100.0, 99.0, 90.0, 89.0, 88.0]
        n = len(closes)
        df = pd.DataFrame(
            {
                "timestamp": [base + pd.Timedelta(hours=i) for i in range(n)],
                "open": [c + 0.1 for c in closes],
                "high": [c + 0.2 for c in closes],
                "low": [c - 5.0 if i >= 12 else c - 0.2 for i, c in enumerate(closes)],
                "close": closes,
                "volume": [1000.0] * n,
            }
        )
        strat = ScriptedStrategy({8: Signal.BUY})
        bt = Backtester(
            strat,
            fee_pct=0.0,
            slippage_pct=0.0,
            atr_period=2,
            sl_atr_mult=1.0,
            tp_atr_mult=10.0,
        )
        fixed_atr = pd.Series([np.nan, np.nan] + [2.0] * (n - 2))
        monkeypatch.setattr(
            "engine.backtest.atr_engine.atr_indicator",
            lambda frame, period: fixed_atr.iloc[: len(frame)].copy(),
        )
        result = bt.run(df)
        assert result.total_trades >= 1
        assert result.trade_records[0].exit_reason == "stop"

    def test_short_lifecycle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        df = _trending_ohlcv(20, start=100.0, step=-0.5)
        strat = ScriptedStrategy({5: Signal.SELL}, allow_short=True)
        bt = Backtester(
            strat,
            fee_pct=0.0,
            slippage_pct=0.0,
            atr_period=2,
            sl_atr_mult=1.0,
            tp_atr_mult=1.0,
        )
        fixed_atr = pd.Series([np.nan, np.nan] + [1.0] * (len(df) - 2))
        monkeypatch.setattr(
            "engine.backtest.atr_engine.atr_indicator",
            lambda frame, period: fixed_atr.iloc[: len(frame)].copy(),
        )
        result = bt.run(df)
        assert result.total_trades >= 1
        assert result.trade_records[0].side == "short"

    def test_invalid_init(self) -> None:
        with pytest.raises(ValueError):
            Backtester(ScriptedStrategy({}), initial_balance=0)
        with pytest.raises(ValueError):
            Backtester(ScriptedStrategy({}), fee_pct=-0.1)
        with pytest.raises(ValueError):
            Backtester(ScriptedStrategy({}), risk_per_trade_pct=0)

    def test_fixed_rr_default_exit_mode_metadata(self, monkeypatch: pytest.MonkeyPatch) -> None:
        df = _trending_ohlcv(20, start=100.0, step=5.0)
        strat = ScriptedStrategy({5: Signal.BUY})
        bt = Backtester(
            strat,
            fee_pct=0.0,
            slippage_pct=0.0,
            atr_period=2,
            sl_atr_mult=1.0,
            tp_atr_mult=1.0,
        )
        fixed_atr = pd.Series([np.nan, np.nan] + [1.0] * (len(df) - 2))
        monkeypatch.setattr(
            "engine.backtest.atr_engine.atr_indicator",
            lambda frame, period: fixed_atr.iloc[: len(frame)].copy(),
        )
        result = bt.run(df)
        assert result.exit_mode == "fixed_rr"
        assert result.atr_mult_trail is None
        assert result.total_trades >= 1
        assert result.trade_records[0].exit_reason == "target"
