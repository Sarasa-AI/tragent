"""Backtest engine: execution costs, no-lookahead, edges, and metrics."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from engine.backtest.engine import run_backtest
from engine.backtest.execution import apply_slippage, fee_amount, fill_price
from engine.backtest.metrics import (
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    total_return,
    win_rate,
)
from engine.backtest.types import Trade
from engine.config import BacktestConfig
from engine.signals.types import Direction, Signal


def _bars(
    opens: list[float],
    closes: list[float] | None = None,
    *,
    symbol: str = "BTC/USDT",
) -> pd.DataFrame:
    closes = closes if closes is not None else opens
    n = len(opens)
    base = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(hours=4 * i) for i in range(n)],
            "open": opens,
            "high": [max(o, c) for o, c in zip(opens, closes, strict=True)],
            "low": [min(o, c) for o, c in zip(opens, closes, strict=True)],
            "close": closes,
            "volume": [1000.0] * n,
            "symbol": symbol,
            "market_type": "crypto",
            "timeframe": "4h",
        }
    )


def _sig(
    ts: pd.Timestamp,
    direction: Direction,
    *,
    strength: float = 1.0,
    reason: str = "test",
) -> Signal:
    return Signal(
        timestamp=ts,
        symbol="BTC/USDT",
        timeframe="4h",
        direction=direction,
        strength=strength,
        reason=reason,
        indicator_snapshot={},
    )


def _trade(
    net_pnl: float,
    *,
    pnl: float | None = None,
    fee: float = 0.0,
) -> Trade:
    ts = pd.Timestamp("2024-01-01", tz="UTC")
    return Trade(
        entry_time=ts,
        exit_time=ts,
        symbol="BTC/USDT",
        direction=Direction.LONG,
        entry_price=100.0,
        exit_price=100.0,
        size=1.0,
        pnl=pnl if pnl is not None else net_pnl,
        net_pnl=net_pnl,
        fee=fee,
        reason="fixture",
    )


class TestBacktestConfig:
    def test_defaults(self) -> None:
        cfg = BacktestConfig()
        assert cfg.initial_capital == 10000.0
        assert cfg.fee_rate == 0.0006
        assert cfg.slippage == 0.0002
        assert cfg.position_size_pct == 1.0
        assert cfg.execution_price == "next_open"

    def test_rejects_invalid(self) -> None:
        with pytest.raises(ValueError, match="initial_capital"):
            BacktestConfig(initial_capital=0.0)
        with pytest.raises(ValueError, match="fee_rate"):
            BacktestConfig(fee_rate=-0.1)
        with pytest.raises(ValueError, match="slippage"):
            BacktestConfig(slippage=-0.1)
        with pytest.raises(ValueError, match="position_size_pct"):
            BacktestConfig(position_size_pct=0.0)
        with pytest.raises(ValueError, match="execution_price"):
            BacktestConfig(execution_price="close")


class TestExecution:
    def test_slippage_buy_and_sell_sides(self) -> None:
        slip = 0.001
        assert apply_slippage(100.0, Direction.LONG, slip, is_entry=True) == pytest.approx(
            100.1
        )
        assert apply_slippage(100.0, Direction.LONG, slip, is_entry=False) == pytest.approx(
            99.9
        )
        assert apply_slippage(100.0, Direction.SHORT, slip, is_entry=True) == pytest.approx(
            99.9
        )
        assert apply_slippage(100.0, Direction.SHORT, slip, is_entry=False) == pytest.approx(
            100.1
        )

    def test_slippage_rejects_flat(self) -> None:
        with pytest.raises(ValueError, match="LONG or SHORT"):
            apply_slippage(100.0, Direction.FLAT, 0.001, is_entry=True)

    def test_fee_amount(self) -> None:
        assert fee_amount(10_000.0, 0.0006) == pytest.approx(6.0)

    def test_fill_price_next_open(self) -> None:
        cfg = BacktestConfig(slippage=0.0002)
        assert fill_price(100.0, Direction.LONG, cfg, is_entry=True) == pytest.approx(
            100.0 * 1.0002
        )
        assert fill_price(100.0, Direction.SHORT, cfg, is_entry=True) == pytest.approx(
            100.0 * 0.9998
        )

    def test_fill_price_rejects_bad_policy(self) -> None:
        cfg = BacktestConfig()
        object.__setattr__(cfg, "execution_price", "close")  # bypass frozen validate
        with pytest.raises(ValueError, match="unsupported execution_price"):
            fill_price(100.0, Direction.LONG, cfg, is_entry=True)


class TestNoLookahead:
    def test_signal_at_i_fills_on_i_plus_1_open(self) -> None:
        # Bar0 close=50, bar1 open=200 — fill must use 200, never 50.
        df = _bars(opens=[100.0, 200.0, 210.0], closes=[50.0, 205.0, 215.0])
        cfg = BacktestConfig(
            initial_capital=10_000.0,
            fee_rate=0.0,
            slippage=0.0,
            position_size_pct=1.0,
        )
        signals = [_sig(df["timestamp"].iloc[0], Direction.LONG, reason="enter")]
        result = run_backtest(df, signals, cfg)

        assert len(result.trades) == 1
        trade = result.trades[0]
        assert trade.entry_price == pytest.approx(200.0)
        assert trade.entry_price != pytest.approx(50.0)
        assert trade.entry_time == df["timestamp"].iloc[1]


class TestExecutionCosts:
    def test_fees_and_slippage_on_round_trip(self) -> None:
        df = _bars(opens=[100.0, 100.0, 110.0], closes=[100.0, 105.0, 110.0])
        cfg = BacktestConfig(
            initial_capital=10_000.0,
            fee_rate=0.001,
            slippage=0.001,
            position_size_pct=1.0,
        )
        ts0, ts1 = df["timestamp"].iloc[0], df["timestamp"].iloc[1]
        signals = [
            _sig(ts0, Direction.LONG, reason="enter"),
            _sig(ts1, Direction.FLAT, reason="exit"),
        ]
        result = run_backtest(df, signals, cfg)
        assert len(result.trades) == 1
        trade = result.trades[0]

        entry = 100.0 * (1.0 + 0.001)  # bar1 open with buy slippage
        exit_px = 110.0 * (1.0 - 0.001)  # bar2 open, sell side for long exit
        # Full notional + fee must fit in cash → size = cash / (entry * (1 + fee_rate))
        size = 10_000.0 / (entry * (1.0 + 0.001))
        entry_fee = entry * size * 0.001
        exit_fee = exit_px * size * 0.001
        pnl = (exit_px - entry) * size
        net = pnl - entry_fee - exit_fee

        assert trade.entry_price == pytest.approx(entry)
        assert trade.exit_price == pytest.approx(exit_px)
        assert trade.size == pytest.approx(size)
        assert trade.pnl == pytest.approx(pnl)
        assert trade.fee == pytest.approx(entry_fee + exit_fee)
        assert trade.net_pnl == pytest.approx(net)


class TestHoldAndShort:
    def test_same_direction_is_hold(self) -> None:
        df = _bars(opens=[100.0, 100.0, 110.0], closes=[100.0, 105.0, 110.0])
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0)
        signals = [
            _sig(df["timestamp"].iloc[0], Direction.LONG, reason="enter"),
            _sig(df["timestamp"].iloc[1], Direction.LONG, reason="hold"),
        ]
        result = run_backtest(df, signals, cfg)
        assert len(result.trades) == 1
        assert result.trades[0].reason == "end_of_data"
        assert result.trades[0].entry_price == pytest.approx(100.0)
        assert result.trades[0].exit_price == pytest.approx(110.0)

    def test_short_round_trip(self) -> None:
        df = _bars(opens=[100.0, 100.0, 90.0], closes=[100.0, 95.0, 90.0])
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0, initial_capital=10_000.0)
        signals = [
            _sig(df["timestamp"].iloc[0], Direction.SHORT, reason="enter"),
            _sig(df["timestamp"].iloc[1], Direction.FLAT, reason="exit"),
        ]
        result = run_backtest(df, signals, cfg)
        assert len(result.trades) == 1
        trade = result.trades[0]
        assert trade.direction is Direction.SHORT
        assert trade.entry_price == pytest.approx(100.0)
        assert trade.exit_price == pytest.approx(90.0)
        assert trade.pnl == pytest.approx((100.0 - 90.0) * trade.size)
        assert trade.net_pnl > 0.0


class TestFlip:
    def test_long_to_short_closes_then_opens(self) -> None:
        df = _bars(opens=[100.0, 100.0, 100.0, 90.0], closes=[100.0, 100.0, 100.0, 90.0])
        cfg = BacktestConfig(
            initial_capital=10_000.0,
            fee_rate=0.001,
            slippage=0.0,
            position_size_pct=1.0,
        )
        signals = [
            _sig(df["timestamp"].iloc[0], Direction.LONG, reason="long"),
            _sig(df["timestamp"].iloc[1], Direction.SHORT, reason="flip"),
            _sig(df["timestamp"].iloc[2], Direction.FLAT, reason="exit"),
        ]
        result = run_backtest(df, signals, cfg)
        assert len(result.trades) == 2
        assert result.trades[0].direction is Direction.LONG
        assert result.trades[0].reason == "flip"
        assert result.trades[1].direction is Direction.SHORT
        # Long close + short open both at bar2 open=100; fees on both legs of flip.
        assert result.trades[0].fee > 0.0
        assert result.trades[1].fee > 0.0


class TestEdgeCases:
    def test_zero_trades(self) -> None:
        df = _bars(opens=[100.0, 101.0, 102.0])
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0)
        result = run_backtest(df, [], cfg)
        assert result.trades == []
        assert result.metrics["n_trades"] == 0.0
        assert all(v == pytest.approx(10_000.0) for v in result.equity_curve)

    def test_continuous_wins(self) -> None:
        # Long into rising opens: enter bar1@100, exit bar2@110, enter bar3@120 end-close@130
        df = _bars(
            opens=[90.0, 100.0, 110.0, 120.0],
            closes=[95.0, 105.0, 115.0, 130.0],
        )
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0, initial_capital=10_000.0)
        signals = [
            _sig(df["timestamp"].iloc[0], Direction.LONG),
            _sig(df["timestamp"].iloc[1], Direction.FLAT),
            _sig(df["timestamp"].iloc[2], Direction.LONG),
        ]
        result = run_backtest(df, signals, cfg)
        assert len(result.trades) >= 1
        assert all(t.net_pnl > 0.0 for t in result.trades)
        assert result.metrics["win_rate"] == pytest.approx(1.0)

    def test_continuous_losses(self) -> None:
        df = _bars(
            opens=[100.0, 100.0, 90.0, 80.0],
            closes=[100.0, 95.0, 85.0, 70.0],
        )
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0, initial_capital=10_000.0)
        signals = [
            _sig(df["timestamp"].iloc[0], Direction.LONG),
            _sig(df["timestamp"].iloc[1], Direction.FLAT),
            _sig(df["timestamp"].iloc[2], Direction.LONG),
        ]
        result = run_backtest(df, signals, cfg)
        assert len(result.trades) >= 1
        assert all(t.net_pnl < 0.0 for t in result.trades)
        assert result.metrics["win_rate"] == pytest.approx(0.0)

    def test_zero_capital_protection(self) -> None:
        df = _bars(opens=[100.0, 100.0, 100.0, 100.0], closes=[100.0, 50.0, 40.0, 30.0])
        # Huge fees so after a losing trade cash may be depleted; subsequent opens skipped.
        cfg = BacktestConfig(
            initial_capital=100.0,
            fee_rate=0.4,
            slippage=0.0,
            position_size_pct=1.0,
        )
        signals = [
            _sig(df["timestamp"].iloc[0], Direction.LONG, reason="first"),
            _sig(df["timestamp"].iloc[1], Direction.FLAT, reason="exit"),
            _sig(df["timestamp"].iloc[2], Direction.LONG, reason="second"),
        ]
        result = run_backtest(df, signals, cfg)
        # At most one completed trade if capital wiped; never negative equity crash.
        assert all(v >= 0.0 for v in result.equity_curve)
        # Second entry may be skipped when cash insufficient after fees.
        second_entries = [t for t in result.trades if t.reason == "second"]
        assert len(second_entries) == 0 or result.equity_curve.iloc[-1] >= 0.0

    def test_empty_dataframe(self) -> None:
        cfg = BacktestConfig()
        result = run_backtest(pd.DataFrame(), [], cfg)
        assert result.trades == []
        assert result.equity_curve.empty


class TestMetrics:
    def test_total_return(self) -> None:
        eq = pd.Series([100.0, 110.0, 120.0])
        assert total_return(eq) == pytest.approx(0.2)
        assert total_return(pd.Series([100.0])) == 0.0
        assert total_return(pd.Series(dtype=float)) == 0.0
        assert total_return(pd.Series([0.0, 10.0])) == 0.0

    def test_sharpe_ratio(self) -> None:
        rets = pd.Series([0.01, 0.02, -0.005, 0.015])
        expected = float(rets.mean() / rets.std(ddof=0))
        assert sharpe_ratio(rets) == pytest.approx(expected)
        assert sharpe_ratio(pd.Series([0.1, 0.1, 0.1])) == 0.0
        assert sharpe_ratio(pd.Series(dtype=float)) == 0.0

    def test_max_drawdown(self) -> None:
        eq = pd.Series([100.0, 120.0, 90.0, 95.0])
        # Peak 120 -> 90 = -25%
        assert max_drawdown(eq) == pytest.approx(-0.25)
        assert max_drawdown(pd.Series(dtype=float)) == 0.0

    def test_win_rate_and_profit_factor(self) -> None:
        trades = [_trade(10.0), _trade(-5.0), _trade(15.0)]
        assert win_rate(trades) == pytest.approx(2 / 3)
        assert profit_factor(trades) == pytest.approx(25.0 / 5.0)
        assert win_rate([]) == 0.0
        assert profit_factor([]) == 0.0
        assert profit_factor([_trade(10.0), _trade(5.0)]) == math.inf
        assert profit_factor([_trade(0.0), _trade(0.0)]) == 0.0

    def test_result_metrics_populated(self) -> None:
        df = _bars(opens=[100.0, 100.0, 110.0], closes=[100.0, 105.0, 110.0])
        cfg = BacktestConfig(fee_rate=0.0, slippage=0.0)
        signals = [
            _sig(df["timestamp"].iloc[0], Direction.LONG),
            _sig(df["timestamp"].iloc[1], Direction.FLAT),
        ]
        result = run_backtest(df, signals, cfg)
        for key in (
            "total_return",
            "sharpe_ratio",
            "max_drawdown",
            "win_rate",
            "profit_factor",
            "n_trades",
        ):
            assert key in result.metrics
        assert result.metrics["n_trades"] == pytest.approx(1.0)
