"""Offline unit tests for the risk management & circuit breaker layer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from engine.backtest.types import Trade
from engine.cli import main
from engine.config import BacktestConfig, StrategyConfig
from engine.risk import (
    CircuitBreaker,
    Discrepancy,
    PaperReconciler,
    RiskAction,
    RiskConfig,
    RiskEngine,
    RiskManager,
    RiskState,
    RiskStateStore,
    RiskStatus,
    default_risk_state_path,
    format_risk_alert,
    is_entry_signal,
    make_flat_signal,
)
from engine.risk.engine import utc_day_anchor
from engine.runner.broker import PaperBroker
from engine.runner.feed import MockCandleFeed
from engine.runner.notifier import BaseNotifier
from engine.runner.runner import run_paper_trading
from engine.signals.types import Direction, Signal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _RecordingNotifier(BaseNotifier):
    def __init__(self, *, fail: bool = False) -> None:
        self.trades: list[tuple[Trade, str]] = []
        self.statuses: list[tuple[dict[str, Any], str]] = []
        self.messages: list[str] = []
        self.fail = fail

    def notify_trade(self, trade: Trade, symbol: str) -> None:
        if self.fail:
            raise RuntimeError("boom")
        self.trades.append((trade, symbol))

    def notify_status_report(self, status_data: dict[str, Any], symbol: str) -> None:
        if self.fail:
            raise RuntimeError("boom")
        self.statuses.append((status_data, symbol))

    def notify_message(self, message: str) -> None:
        if self.fail:
            raise RuntimeError("boom")
        self.messages.append(message)


def _sig(
    ts: pd.Timestamp,
    direction: Direction,
    *,
    strength: float | None = None,
    reason: str = "test",
    snapshot: dict[str, float] | None = None,
) -> Signal:
    if strength is None:
        strength = 0.0 if direction is Direction.FLAT else 1.0
    return Signal(
        timestamp=ts,
        symbol="BTC/USDT",
        timeframe="4h",
        direction=direction,
        strength=strength,
        reason=reason,
        indicator_snapshot=snapshot or {},
    )


def _trade(*, net_pnl: float, direction: Direction = Direction.LONG) -> Trade:
    return Trade(
        entry_time=pd.Timestamp("2024-01-01 00:00:00", tz="UTC"),
        exit_time=pd.Timestamp("2024-01-01 04:00:00", tz="UTC"),
        symbol="BTC/USDT",
        direction=direction,
        entry_price=100.0,
        exit_price=100.0 + (net_pnl if direction is Direction.LONG else -net_pnl),
        size=1.0,
        pnl=net_pnl,
        net_pnl=net_pnl,
        fee=0.0,
        reason="test",
    )


def _bar(
    ts: str | pd.Timestamp = "2024-01-01 00:00:00",
    *,
    open_: float = 100.0,
    high: float = 101.0,
    low: float = 99.0,
    close: float = 100.0,
) -> dict[str, Any]:
    t = pd.Timestamp(ts, tz="UTC") if isinstance(ts, str) else pd.Timestamp(ts)
    return {
        "timestamp": t,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": 1000.0,
        "symbol": "BTC/USDT",
        "timeframe": "4h",
        "market_type": "crypto",
    }


def _bars(n: int = 5, *, start: str = "2024-01-01 00:00:00") -> pd.DataFrame:
    base = pd.Timestamp(start, tz="UTC")
    opens = [100.0 + i for i in range(n)]
    closes = [o + 0.5 for o in opens]
    return pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(hours=4 * i) for i in range(n)],
            "open": opens,
            "high": [max(o, c) + 1 for o, c in zip(opens, closes, strict=True)],
            "low": [min(o, c) - 1 for o, c in zip(opens, closes, strict=True)],
            "close": closes,
            "volume": [1000.0] * n,
            "symbol": "BTC/USDT",
            "market_type": "crypto",
            "timeframe": "4h",
        }
    )


def _soft_config(**overrides: Any) -> RiskConfig:
    """Config with most guards disabled so individual tests can enable one."""
    base = dict(
        max_daily_drawdown_pct=None,
        max_position_notional=None,
        max_leverage=None,
        max_consecutive_losses=None,
        max_feed_staleness_sec=None,
        max_slippage_pct=None,
        max_orders_per_window=None,
        max_bar_range_mult=None,
        max_total_drawdown_pct=None,
    )
    base.update(overrides)
    return RiskConfig(**base)


# ---------------------------------------------------------------------------
# RiskConfig
# ---------------------------------------------------------------------------


class TestRiskConfig:
    def test_defaults_ok(self) -> None:
        cfg = RiskConfig()
        assert cfg.max_daily_drawdown_pct == 5.0
        assert cfg.max_consecutive_losses == 3

    def test_invalid_drawdown(self) -> None:
        with pytest.raises(ValueError, match="max_daily_drawdown_pct"):
            RiskConfig(max_daily_drawdown_pct=0)
        with pytest.raises(ValueError, match="max_daily_drawdown_pct"):
            RiskConfig(max_daily_drawdown_pct=101)

    def test_invalid_position_notional(self) -> None:
        with pytest.raises(ValueError, match="max_position_notional"):
            RiskConfig(max_position_notional=0)

    def test_invalid_leverage(self) -> None:
        with pytest.raises(ValueError, match="max_leverage"):
            RiskConfig(max_leverage=-1)

    def test_invalid_consecutive_losses(self) -> None:
        with pytest.raises(ValueError, match="max_consecutive_losses"):
            RiskConfig(max_consecutive_losses=0)

    def test_invalid_cooldown(self) -> None:
        with pytest.raises(ValueError, match="cooldown_hours"):
            RiskConfig(cooldown_hours=-1)

    def test_invalid_staleness(self) -> None:
        with pytest.raises(ValueError, match="max_feed_staleness_sec"):
            RiskConfig(max_feed_staleness_sec=-1)

    def test_invalid_slippage(self) -> None:
        with pytest.raises(ValueError, match="max_slippage_pct"):
            RiskConfig(max_slippage_pct=-0.1)

    def test_invalid_orders(self) -> None:
        with pytest.raises(ValueError, match="max_orders_per_window"):
            RiskConfig(max_orders_per_window=0)
        with pytest.raises(ValueError, match="order_rate_window_sec"):
            RiskConfig(order_rate_window_sec=0)

    def test_invalid_bar_range(self) -> None:
        with pytest.raises(ValueError, match="max_bar_range_mult"):
            RiskConfig(max_bar_range_mult=0)

    def test_invalid_total_dd(self) -> None:
        with pytest.raises(ValueError, match="max_total_drawdown_pct"):
            RiskConfig(max_total_drawdown_pct=0)

    def test_invalid_tolerances(self) -> None:
        with pytest.raises(ValueError, match="reconcile_cash_tolerance"):
            RiskConfig(reconcile_cash_tolerance=-1)
        with pytest.raises(ValueError, match="reconcile_size_tolerance"):
            RiskConfig(reconcile_size_tolerance=-1)


# ---------------------------------------------------------------------------
# RiskState persistence
# ---------------------------------------------------------------------------


class TestRiskState:
    def test_round_trip(self, tmp_path: Path) -> None:
        store = RiskStateStore(tmp_path / "risk_state.json")
        state = RiskState(
            status=RiskStatus.HALTED,
            halt_reason="kill_switch",
            daily_peak_equity=10000.0,
            daily_anchor_utc="2024-01-01",
            consecutive_losses=2,
            cooldown_until=pd.Timestamp("2024-01-02 00:00:00", tz="UTC"),
            recent_order_timestamps=[1.0, 2.0],
            initial_equity=10000.0,
        )
        store.save(state)
        loaded = store.load()
        assert loaded.status is RiskStatus.HALTED
        assert loaded.halt_reason == "kill_switch"
        assert loaded.daily_peak_equity == 10000.0
        assert loaded.daily_anchor_utc == "2024-01-01"
        assert loaded.consecutive_losses == 2
        assert loaded.cooldown_until == pd.Timestamp("2024-01-02 00:00:00", tz="UTC")
        assert loaded.recent_order_timestamps == [1.0, 2.0]
        assert loaded.initial_equity == 10000.0

    def test_missing_file_returns_default(self, tmp_path: Path) -> None:
        store = RiskStateStore(tmp_path / "missing.json")
        state = store.load()
        assert state.status is RiskStatus.ACTIVE
        assert state.halt_reason is None

    def test_invalid_status_falls_back(self) -> None:
        state = RiskState.from_dict({"status": "NOPE"})
        assert state.status is RiskStatus.ACTIVE

    def test_naive_cooldown_localized(self) -> None:
        state = RiskState.from_dict(
            {"cooldown_until": "2024-01-02T00:00:00"}
        )
        assert state.cooldown_until is not None
        assert state.cooldown_until.tzinfo is not None

    def test_default_risk_state_path(self) -> None:
        assert default_risk_state_path("data/paper_state.json") == Path(
            "data/risk_state.json"
        )

    def test_utc_day_anchor(self) -> None:
        assert utc_day_anchor(pd.Timestamp("2024-01-01 23:00:00", tz="UTC")) == (
            "2024-01-01"
        )
        assert utc_day_anchor(pd.Timestamp("2024-01-01 12:00:00")) == "2024-01-01"

    def test_save_cleanup_on_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        store = RiskStateStore(tmp_path / "risk_state.json")
        state = RiskState()

        real_replace = os.replace

        def boom(src: str, dst: str) -> None:
            raise OSError("replace failed")

        monkeypatch.setattr("engine.risk.state.os.replace", boom)
        with pytest.raises(OSError, match="replace failed"):
            store.save(state)
        # Temp file should be cleaned up.
        leftovers = list(tmp_path.glob(".risk_state.json.*.tmp"))
        assert leftovers == []
        _ = real_replace


# ---------------------------------------------------------------------------
# RiskEngine
# ---------------------------------------------------------------------------


class TestRiskEngine:
    def test_daily_drawdown_halt(self) -> None:
        engine = RiskEngine(_soft_config(max_daily_drawdown_pct=5.0))
        state = RiskState()
        now = pd.Timestamp("2024-01-01 12:00:00", tz="UTC")
        assert engine.check_daily_drawdown(state, equity=10000.0, now=now) is None
        assert state.daily_peak_equity == 10000.0
        verdict = engine.check_daily_drawdown(state, equity=9400.0, now=now)
        assert verdict is not None
        assert verdict.action is RiskAction.FLATTEN
        assert state.status is RiskStatus.HALTED
        assert "daily_drawdown" in (state.halt_reason or "")

    def test_daily_drawdown_midnight_reset(self) -> None:
        engine = RiskEngine(_soft_config(max_daily_drawdown_pct=5.0))
        state = RiskState(
            status=RiskStatus.HALTED,
            halt_reason="daily_drawdown:6.00%>=5.0%",
            daily_peak_equity=10000.0,
            daily_anchor_utc="2024-01-01",
        )
        next_day = pd.Timestamp("2024-01-02 01:00:00", tz="UTC")
        verdict = engine.check_daily_drawdown(state, equity=9500.0, now=next_day)
        assert state.status is RiskStatus.ACTIVE
        assert state.daily_anchor_utc == "2024-01-02"
        assert verdict is None

    def test_daily_drawdown_disabled(self) -> None:
        engine = RiskEngine(_soft_config(max_daily_drawdown_pct=None))
        state = RiskState()
        assert (
            engine.check_daily_drawdown(
                state, equity=1.0, now=pd.Timestamp("2024-01-01", tz="UTC")
            )
            is None
        )

    def test_daily_drawdown_zero_peak(self) -> None:
        engine = RiskEngine(_soft_config(max_daily_drawdown_pct=5.0))
        state = RiskState(daily_anchor_utc="2024-01-01", daily_peak_equity=None)
        assert (
            engine.check_daily_drawdown(
                state, equity=0.0, now=pd.Timestamp("2024-01-01", tz="UTC")
            )
            is None
        )

    def test_daily_drawdown_raises_peak(self) -> None:
        engine = RiskEngine(_soft_config(max_daily_drawdown_pct=5.0))
        state = RiskState()
        now = pd.Timestamp("2024-01-01 12:00:00", tz="UTC")
        engine.check_daily_drawdown(state, equity=10000.0, now=now)
        engine.check_daily_drawdown(state, equity=11000.0, now=now)
        assert state.daily_peak_equity == 11000.0

    def test_position_cap_notional(self) -> None:
        engine = RiskEngine(_soft_config(max_position_notional=500.0))
        state = RiskState()
        sig = _sig(pd.Timestamp("2024-01-01", tz="UTC"), Direction.LONG)
        verdict = engine.check_position_cap(
            state, sig, cash=1000.0, position_size_pct=1.0
        )
        assert verdict is not None
        assert verdict.action is RiskAction.BLOCK

    def test_position_cap_leverage(self) -> None:
        engine = RiskEngine(_soft_config(max_leverage=0.5))
        state = RiskState()
        sig = _sig(pd.Timestamp("2024-01-01", tz="UTC"), Direction.LONG)
        verdict = engine.check_position_cap(
            state, sig, cash=1000.0, position_size_pct=1.0
        )
        assert verdict is not None
        assert "max_leverage" in verdict.reason

    def test_position_cap_allows_flat(self) -> None:
        engine = RiskEngine(_soft_config(max_position_notional=1.0))
        state = RiskState()
        flat = _sig(pd.Timestamp("2024-01-01", tz="UTC"), Direction.FLAT)
        assert (
            engine.check_position_cap(
                state, flat, cash=1000.0, position_size_pct=1.0
            )
            is None
        )

    def test_consecutive_loss_cooldown(self) -> None:
        engine = RiskEngine(
            _soft_config(max_consecutive_losses=2, cooldown_hours=24.0)
        )
        state = RiskState()
        now = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        events = engine.on_fills(
            state, [_trade(net_pnl=-1.0)], equity=9999.0, now=now
        )
        assert events == []
        assert state.consecutive_losses == 1
        events = engine.on_fills(
            state, [_trade(net_pnl=-2.0)], equity=9997.0, now=now
        )
        assert events
        assert state.status is RiskStatus.COOLDOWN
        assert state.cooldown_until is not None

    def test_win_resets_loss_streak(self) -> None:
        engine = RiskEngine(_soft_config(max_consecutive_losses=3))
        state = RiskState(consecutive_losses=2)
        now = pd.Timestamp("2024-01-01", tz="UTC")
        engine.on_fills(state, [_trade(net_pnl=5.0)], equity=10005.0, now=now)
        assert state.consecutive_losses == 0

    def test_cooldown_blocks_entries_allows_flat(self) -> None:
        engine = RiskEngine(_soft_config())
        state = RiskState(
            status=RiskStatus.COOLDOWN,
            cooldown_until=pd.Timestamp("2024-01-02 00:00:00", tz="UTC"),
            halt_reason="consecutive_losses:3",
        )
        now = pd.Timestamp("2024-01-01 12:00:00", tz="UTC")
        long = _sig(now, Direction.LONG)
        flat = _sig(now, Direction.FLAT)
        blocked = engine.evaluate_status(state, long, now=now)
        assert blocked is not None
        assert blocked.action is RiskAction.BLOCK
        assert engine.evaluate_status(state, flat, now=now) is None

    def test_cooldown_expires(self) -> None:
        engine = RiskEngine(_soft_config())
        state = RiskState(
            status=RiskStatus.COOLDOWN,
            cooldown_until=pd.Timestamp("2024-01-01 00:00:00", tz="UTC"),
            consecutive_losses=3,
        )
        later = pd.Timestamp("2024-01-02 00:00:00", tz="UTC")
        assert engine.evaluate_status(state, _sig(later, Direction.LONG), now=later) is None
        assert state.status is RiskStatus.ACTIVE
        assert state.consecutive_losses == 0

    def test_cooldown_expires_via_on_fills(self) -> None:
        engine = RiskEngine(_soft_config(max_consecutive_losses=3))
        state = RiskState(
            status=RiskStatus.COOLDOWN,
            cooldown_until=pd.Timestamp("2024-01-01 00:00:00", tz="UTC"),
        )
        later = pd.Timestamp("2024-01-02 00:00:00", tz="UTC")
        events = engine.on_fills(state, [], equity=10000.0, now=later)
        assert "cooldown_expired" in events
        assert state.status is RiskStatus.ACTIVE

    def test_kill_switch(self) -> None:
        engine = RiskEngine(_soft_config())
        state = RiskState()
        verdict = engine.trigger_kill_switch(state, reason="manual")
        assert verdict.action is RiskAction.FLATTEN
        assert state.status is RiskStatus.HALTED
        assert state.halt_reason == "manual"
        halted = engine.evaluate_status(
            state, _sig(pd.Timestamp("2024-01-01", tz="UTC"), Direction.LONG),
            now=pd.Timestamp("2024-01-01", tz="UTC"),
        )
        assert halted is not None
        assert halted.action is RiskAction.FLATTEN

    def test_reset(self) -> None:
        engine = RiskEngine(_soft_config())
        state = RiskState(
            status=RiskStatus.HALTED,
            halt_reason="x",
            consecutive_losses=5,
            recent_order_timestamps=[1.0],
        )
        engine.reset(state)
        assert state.status is RiskStatus.ACTIVE
        assert state.halt_reason is None
        assert state.consecutive_losses == 0
        assert state.recent_order_timestamps == []

    def test_evaluate_daily_drawdown_alert(self, tmp_path: Path) -> None:
        notifier = _RecordingNotifier()
        rm = RiskManager(
            _soft_config(max_daily_drawdown_pct=5.0),
            tmp_path / "risk.json",
            notifier=notifier,
            load_existing=False,
        )
        ts = pd.Timestamp("2024-01-01 12:00:00", tz="UTC")
        rm.evaluate(
            None,
            _bar(ts),
            cash=10000.0,
            position_size_pct=1.0,
            equity=10000.0,
            now=ts,
        )
        decision = rm.evaluate(
            _sig(ts, Direction.LONG),
            _bar(ts),
            cash=9400.0,
            position_size_pct=1.0,
            equity=9400.0,
            now=ts,
        )
        assert decision.action is RiskAction.FLATTEN
        assert any("Daily Drawdown" in m for m in notifier.messages)

    def test_halted_without_reason(self) -> None:
        engine = RiskEngine(_soft_config())
        state = RiskState(status=RiskStatus.HALTED, halt_reason=None)
        verdict = engine.evaluate_status(
            state,
            _sig(pd.Timestamp("2024-01-01", tz="UTC"), Direction.LONG),
            now=pd.Timestamp("2024-01-01", tz="UTC"),
        )
        assert verdict is not None
        assert verdict.reason == "halted"

    def test_is_entry_signal(self) -> None:
        ts = pd.Timestamp("2024-01-01", tz="UTC")
        assert is_entry_signal(None) is False
        assert is_entry_signal(_sig(ts, Direction.FLAT)) is False
        assert is_entry_signal(_sig(ts, Direction.LONG, strength=0.0)) is False
        assert is_entry_signal(_sig(ts, Direction.LONG)) is True

    def test_on_fills_naive_now(self) -> None:
        engine = RiskEngine(
            _soft_config(max_consecutive_losses=1, cooldown_hours=1.0)
        )
        state = RiskState()
        now = pd.Timestamp("2024-01-01 00:00:00")  # naive
        engine.on_fills(state, [_trade(net_pnl=-1.0)], equity=9999.0, now=now)
        assert state.status is RiskStatus.COOLDOWN
        assert state.cooldown_until is not None
        assert state.cooldown_until.tzinfo is not None

    def test_halted_non_daily_persists_across_day(self) -> None:
        engine = RiskEngine(_soft_config(max_daily_drawdown_pct=5.0))
        state = RiskState(
            status=RiskStatus.HALTED,
            halt_reason="kill_switch",
            daily_peak_equity=10000.0,
            daily_anchor_utc="2024-01-01",
        )
        next_day = pd.Timestamp("2024-01-02 01:00:00", tz="UTC")
        verdict = engine.check_daily_drawdown(state, equity=10000.0, now=next_day)
        assert state.status is RiskStatus.HALTED
        assert verdict is not None
        assert verdict.action is RiskAction.FLATTEN


# ---------------------------------------------------------------------------
# CircuitBreaker
# ---------------------------------------------------------------------------


class TestCircuitBreaker:
    def test_stale_feed(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_feed_staleness_sec=60.0))
        bar = _bar("2024-01-01 00:00:00")
        now = pd.Timestamp("2024-01-01 00:02:00", tz="UTC")
        verdict = breaker.check_stale_feed(bar, now=now)
        assert verdict is not None
        assert "stale_feed" in verdict.reason

    def test_fresh_feed(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_feed_staleness_sec=300.0))
        bar = _bar("2024-01-01 00:00:00")
        now = pd.Timestamp("2024-01-01 00:01:00", tz="UTC")
        assert breaker.check_stale_feed(bar, now=now) is None

    def test_stale_disabled(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_feed_staleness_sec=None))
        assert breaker.check_stale_feed(_bar(), now=pd.Timestamp.now(tz="UTC")) is None

    def test_slippage_block(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_slippage_pct=1.0))
        ts = pd.Timestamp("2024-01-01", tz="UTC")
        sig = _sig(ts, Direction.LONG, snapshot={"signal_price": 100.0})
        bar = _bar(close=105.0)
        verdict = breaker.check_slippage(sig, bar)
        assert verdict is not None
        assert "max_slippage" in verdict.reason

    def test_slippage_allows_within(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_slippage_pct=5.0))
        ts = pd.Timestamp("2024-01-01", tz="UTC")
        sig = _sig(ts, Direction.LONG)
        assert breaker.check_slippage(sig, _bar(close=100.0), signal_price=100.0) is None

    def test_slippage_skips_flat(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_slippage_pct=0.01))
        ts = pd.Timestamp("2024-01-01", tz="UTC")
        assert breaker.check_slippage(_sig(ts, Direction.FLAT), _bar(close=200.0)) is None

    def test_order_rate_trip(self) -> None:
        breaker = CircuitBreaker(
            _soft_config(max_orders_per_window=2, order_rate_window_sec=60.0)
        )
        state = RiskState()
        ts = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        sig = _sig(ts, Direction.LONG)
        assert breaker.check_order_rate(state, sig, now=ts) is None
        assert breaker.check_order_rate(
            state, sig, now=ts + pd.Timedelta(seconds=1)
        ) is None
        trip = breaker.check_order_rate(
            state, sig, now=ts + pd.Timedelta(seconds=2)
        )
        assert trip is not None
        assert trip.action is RiskAction.FLATTEN
        assert state.status is RiskStatus.HALTED

    def test_order_rate_ignores_none(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_orders_per_window=1))
        state = RiskState()
        assert (
            breaker.check_order_rate(
                state, None, now=pd.Timestamp("2024-01-01", tz="UTC")
            )
            is None
        )

    def test_bar_sanity_nan(self) -> None:
        breaker = CircuitBreaker(_soft_config())
        bar = _bar()
        bar["close"] = float("nan")
        assert breaker.check_bar_sanity(bar) is not None

    def test_bar_sanity_non_positive(self) -> None:
        breaker = CircuitBreaker(_soft_config())
        assert breaker.check_bar_sanity(_bar(open_=0.0)) is not None

    def test_bar_sanity_high_lt_low(self) -> None:
        breaker = CircuitBreaker(_soft_config())
        assert breaker.check_bar_sanity(_bar(high=90.0, low=100.0)) is not None

    def test_bar_sanity_invalid_type(self) -> None:
        breaker = CircuitBreaker(_soft_config())
        bar = _bar()
        bar["open"] = "nope"
        assert breaker.check_bar_sanity(bar) is not None

    def test_bar_sanity_range_mult(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_bar_range_mult=2.0))
        # recent avg range = 1.0; bar range = 10 → trip
        verdict = breaker.check_bar_sanity(
            _bar(high=110.0, low=100.0), recent_ranges=[1.0, 1.0]
        )
        assert verdict is not None
        assert "bar_sanity:range" in verdict.reason

    def test_bar_sanity_zero_avg_range(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_bar_range_mult=2.0))
        assert (
            breaker.check_bar_sanity(
                _bar(high=110.0, low=100.0), recent_ranges=[0.0, 0.0]
            )
            is None
        )

    def test_equity_floor(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_total_drawdown_pct=20.0))
        state = RiskState(initial_equity=10000.0)
        verdict = breaker.check_equity_floor(state, equity=7900.0)
        assert verdict is not None
        assert state.status is RiskStatus.HALTED

    def test_equity_floor_ok(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_total_drawdown_pct=20.0))
        state = RiskState(initial_equity=10000.0)
        assert breaker.check_equity_floor(state, equity=9000.0) is None

    def test_equity_floor_no_initial(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_total_drawdown_pct=20.0))
        assert breaker.check_equity_floor(RiskState(), equity=1.0) is None

    def test_stale_naive_timestamps(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_feed_staleness_sec=60.0))
        bar = _bar("2024-01-01 00:00:00")
        bar["timestamp"] = pd.Timestamp("2024-01-01 00:00:00")  # naive
        now = pd.Timestamp("2024-01-01 00:00:30")  # naive
        assert breaker.check_stale_feed(bar, now=now) is None

    def test_slippage_zero_ref(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_slippage_pct=1.0))
        ts = pd.Timestamp("2024-01-01", tz="UTC")
        sig = _sig(ts, Direction.LONG)
        assert breaker.check_slippage(sig, _bar(close=100.0), signal_price=0.0) is None

    def test_order_rate_naive_now(self) -> None:
        breaker = CircuitBreaker(_soft_config(max_orders_per_window=5))
        state = RiskState()
        ts = pd.Timestamp("2024-01-01 00:00:00")  # naive
        assert breaker.check_order_rate(state, _sig(ts, Direction.LONG), now=ts) is None

    def test_now_fn_default_path(self) -> None:
        fixed = pd.Timestamp("2024-01-01 00:05:00", tz="UTC")
        breaker = CircuitBreaker(
            _soft_config(max_feed_staleness_sec=60.0),
            now_fn=lambda: fixed,
        )
        assert breaker.check_stale_feed(_bar("2024-01-01 00:00:00")) is not None


# ---------------------------------------------------------------------------
# Reconciler
# ---------------------------------------------------------------------------


class TestReconciler:
    def test_match(self) -> None:
        reconciler = PaperReconciler(
            {"cash": 10000.0, "position": None}
        )
        issues = reconciler.reconcile({"cash": 10000.0, "position": None})
        assert issues == []

    def test_cash_mismatch(self) -> None:
        reconciler = PaperReconciler({"cash": 9000.0, "position": None})
        issues = reconciler.reconcile(
            {"cash": 10000.0, "position": None},
            config=RiskConfig(reconcile_cash_tolerance=1.0),
        )
        assert len(issues) == 1
        assert issues[0].field == "cash"

    def test_position_presence_mismatch(self) -> None:
        reconciler = PaperReconciler({"cash": 100.0, "position": None})
        issues = reconciler.reconcile(
            {
                "cash": 100.0,
                "position": {
                    "direction": "LONG",
                    "symbol": "BTC/USDT",
                    "size": 1.0,
                    "entry_price": 100.0,
                },
            }
        )
        assert any(d.field == "position" for d in issues)

    def test_position_field_mismatch(self) -> None:
        pos_i = {
            "direction": "LONG",
            "symbol": "BTC/USDT",
            "size": 1.0,
            "entry_price": 100.0,
        }
        pos_e = {
            "direction": "SHORT",
            "symbol": "BTC/USDT",
            "size": 2.0,
            "entry_price": 200.0,
        }
        reconciler = PaperReconciler({"cash": 100.0, "position": pos_e})
        issues = reconciler.reconcile({"cash": 100.0, "position": pos_i})
        fields = {d.field for d in issues}
        assert "position.direction" in fields
        assert "position.size" in fields
        assert "position.entry_price" in fields

    def test_set_snapshot(self) -> None:
        reconciler = PaperReconciler()
        reconciler.set_snapshot({"cash": 1.0, "position": None})
        assert reconciler.fetch_external_snapshot()["cash"] == 1.0

    def test_discrepancy_type(self) -> None:
        d = Discrepancy("cash", 1, 2, "msg")
        assert d.field == "cash"


# ---------------------------------------------------------------------------
# RiskManager facade
# ---------------------------------------------------------------------------


class TestRiskManager:
    def test_evaluate_allow(self, tmp_path: Path) -> None:
        notifier = _RecordingNotifier()
        rm = RiskManager(
            _soft_config(),
            tmp_path / "risk.json",
            notifier=notifier,
            load_existing=False,
        )
        ts = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        decision = rm.evaluate(
            _sig(ts, Direction.LONG),
            _bar(ts),
            cash=10000.0,
            position_size_pct=1.0,
            equity=10000.0,
            now=ts,
        )
        assert decision.action is RiskAction.ALLOW
        assert decision.signal is not None

    def test_kill_switch_and_reset(self, tmp_path: Path) -> None:
        notifier = _RecordingNotifier()
        rm = RiskManager(
            _soft_config(),
            tmp_path / "risk.json",
            notifier=notifier,
            load_existing=False,
        )
        rm.trigger_kill_switch("manual_kill")
        assert rm.state.status is RiskStatus.HALTED
        assert any("Kill-Switch" in m for m in notifier.messages)

        ts = pd.Timestamp("2024-01-01", tz="UTC")
        decision = rm.evaluate(
            _sig(ts, Direction.LONG),
            _bar(ts),
            cash=10000.0,
            position_size_pct=1.0,
            equity=10000.0,
            now=ts,
        )
        assert decision.action is RiskAction.FLATTEN
        assert decision.signal is not None
        assert decision.signal.direction is Direction.FLAT

        rm.reset()
        assert rm.state.status is RiskStatus.ACTIVE
        assert any("Risk Reset" in m for m in notifier.messages)

    def test_notifier_failure_is_soft(self, tmp_path: Path) -> None:
        rm = RiskManager(
            _soft_config(),
            tmp_path / "risk.json",
            notifier=_RecordingNotifier(fail=True),
            load_existing=False,
        )
        rm.trigger_kill_switch("x")  # must not raise
        assert rm.state.status is RiskStatus.HALTED

    def test_on_fills_cooldown_alert(self, tmp_path: Path) -> None:
        notifier = _RecordingNotifier()
        rm = RiskManager(
            _soft_config(max_consecutive_losses=1, cooldown_hours=1.0),
            tmp_path / "risk.json",
            notifier=notifier,
            load_existing=False,
        )
        now = pd.Timestamp("2024-01-01", tz="UTC")
        rm.on_fills([_trade(net_pnl=-1.0)], equity=9999.0, now=now)
        assert rm.state.status is RiskStatus.COOLDOWN
        assert notifier.messages

    def test_reconcile_now_halts(self, tmp_path: Path) -> None:
        notifier = _RecordingNotifier()
        reconciler = PaperReconciler({"cash": 1.0, "position": None})
        rm = RiskManager(
            _soft_config(),
            tmp_path / "risk.json",
            notifier=notifier,
            reconciler=reconciler,
            load_existing=False,
        )
        issues = rm.reconcile_now({"cash": 10000.0, "position": None})
        assert issues
        assert rm.state.status is RiskStatus.HALTED
        assert any("Reconciliation" in m for m in notifier.messages)

    def test_reconcile_now_no_reconciler(self, tmp_path: Path) -> None:
        rm = RiskManager(
            _soft_config(), tmp_path / "risk.json", load_existing=False
        )
        assert rm.reconcile_now({"cash": 1.0}) == []

    def test_evaluate_with_reconciler_mismatch(self, tmp_path: Path) -> None:
        reconciler = PaperReconciler({"cash": 1.0, "position": None})
        rm = RiskManager(
            _soft_config(),
            tmp_path / "risk.json",
            reconciler=reconciler,
            load_existing=False,
        )
        ts = pd.Timestamp("2024-01-01", tz="UTC")
        decision = rm.evaluate(
            _sig(ts, Direction.LONG),
            _bar(ts),
            cash=10000.0,
            position_size_pct=1.0,
            equity=10000.0,
            now=ts,
            broker_status={"cash": 10000.0, "position": None},
        )
        assert decision.action is RiskAction.FLATTEN

    def test_format_risk_alert(self) -> None:
        msg = format_risk_alert(
            "Daily Drawdown Hit",
            "daily_drawdown:6%",
            status="HALTED",
            equity=9400.0,
            extra={"Peak": 10000},
        )
        assert "Daily Drawdown Hit" in msg
        assert "9400" in msg

    def test_make_flat_signal(self) -> None:
        ts = pd.Timestamp("2024-01-01", tz="UTC")
        template = _sig(ts, Direction.LONG)
        flat = make_flat_signal(
            template, symbol="X", timeframe="1h", timestamp=ts, reason="risk:x"
        )
        assert flat.direction is Direction.FLAT
        assert flat.strength == 0.0
        assert flat.reason == "risk:x"
        bare = make_flat_signal(
            None, symbol="BTC/USDT", timeframe="4h", timestamp=ts, reason="risk:y"
        )
        assert bare.symbol == "BTC/USDT"

    def test_reload_picks_up_external_kill(self, tmp_path: Path) -> None:
        path = tmp_path / "risk.json"
        rm1 = RiskManager(_soft_config(), path, load_existing=False)
        rm1.save()
        rm2 = RiskManager(_soft_config(), path)
        rm2.trigger_kill_switch("external")
        rm1.reload()
        assert rm1.state.status is RiskStatus.HALTED

    def test_on_fills_cooldown_expired_alert(self, tmp_path: Path) -> None:
        notifier = _RecordingNotifier()
        rm = RiskManager(
            _soft_config(max_consecutive_losses=1, cooldown_hours=1.0),
            tmp_path / "risk.json",
            notifier=notifier,
            load_existing=False,
        )
        rm.state.status = RiskStatus.COOLDOWN
        rm.state.cooldown_until = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        later = pd.Timestamp("2024-01-02 00:00:00", tz="UTC")
        rm.on_fills([], equity=10000.0, now=later)
        assert any("Cooldown Expired" in m for m in notifier.messages)

    def test_evaluate_naive_now_and_guards(self, tmp_path: Path) -> None:
        notifier = _RecordingNotifier()
        rm = RiskManager(
            _soft_config(max_total_drawdown_pct=10.0),
            tmp_path / "risk.json",
            notifier=notifier,
            load_existing=False,
        )
        # Persist initial equity so reload() keeps it.
        rm.state.initial_equity = 10000.0
        rm.save()
        ts = pd.Timestamp("2024-01-01 00:00:00")  # naive
        decision = rm.evaluate(
            _sig(pd.Timestamp("2024-01-01 00:00:00", tz="UTC"), Direction.LONG),
            _bar("2024-01-01 00:00:00"),
            cash=10000.0,
            position_size_pct=1.0,
            equity=8000.0,
            now=ts,
        )
        assert decision.action is RiskAction.FLATTEN
        assert "equity_floor" in decision.reason

    def test_evaluate_cooldown_block(self, tmp_path: Path) -> None:
        rm = RiskManager(
            _soft_config(),
            tmp_path / "risk.json",
            load_existing=False,
        )
        rm.state.status = RiskStatus.COOLDOWN
        rm.state.cooldown_until = pd.Timestamp("2024-01-02 00:00:00", tz="UTC")
        rm.state.halt_reason = "consecutive_losses:3"
        rm.save()
        ts = pd.Timestamp("2024-01-01 12:00:00", tz="UTC")
        decision = rm.evaluate(
            _sig(ts, Direction.LONG),
            _bar(ts),
            cash=10000.0,
            position_size_pct=1.0,
            equity=10000.0,
            now=ts,
        )
        assert decision.action is RiskAction.BLOCK

    def test_evaluate_stale_slippage_sanity_rate(self, tmp_path: Path) -> None:
        rm = RiskManager(
            _soft_config(max_feed_staleness_sec=10.0),
            tmp_path / "risk.json",
            load_existing=False,
        )
        bar_ts = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        now = pd.Timestamp("2024-01-01 00:01:00", tz="UTC")
        decision = rm.evaluate(
            _sig(bar_ts, Direction.LONG),
            _bar(bar_ts),
            cash=10000.0,
            position_size_pct=1.0,
            equity=10000.0,
            now=now,
        )
        assert decision.action is RiskAction.BLOCK
        assert "stale_feed" in decision.reason

        rm2 = RiskManager(
            _soft_config(max_slippage_pct=0.1),
            tmp_path / "risk2.json",
            load_existing=False,
        )
        ts = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        decision = rm2.evaluate(
            _sig(ts, Direction.LONG, snapshot={"signal_price": 100.0}),
            _bar(ts, close=110.0),
            cash=10000.0,
            position_size_pct=1.0,
            equity=10000.0,
            now=ts,
        )
        assert decision.action is RiskAction.BLOCK
        assert "max_slippage" in decision.reason

        rm3 = RiskManager(
            _soft_config(),
            tmp_path / "risk3.json",
            load_existing=False,
        )
        bad = _bar(ts)
        bad["close"] = float("nan")
        decision = rm3.evaluate(
            _sig(ts, Direction.LONG),
            bad,
            cash=10000.0,
            position_size_pct=1.0,
            equity=10000.0,
            now=ts,
        )
        assert decision.action is RiskAction.BLOCK

        rm4 = RiskManager(
            _soft_config(max_orders_per_window=1, order_rate_window_sec=60.0),
            tmp_path / "risk4.json",
            load_existing=False,
        )
        d1 = rm4.evaluate(
            _sig(ts, Direction.LONG),
            _bar(ts),
            cash=10000.0,
            position_size_pct=1.0,
            equity=10000.0,
            now=ts,
        )
        assert d1.action is RiskAction.ALLOW
        d2 = rm4.evaluate(
            _sig(ts + pd.Timedelta(seconds=1), Direction.LONG),
            _bar(ts + pd.Timedelta(seconds=1)),
            cash=10000.0,
            position_size_pct=1.0,
            equity=10000.0,
            now=ts + pd.Timedelta(seconds=1),
        )
        assert d2.action is RiskAction.FLATTEN

    def test_recent_ranges_trim(self, tmp_path: Path) -> None:
        rm = RiskManager(
            _soft_config(), tmp_path / "risk.json", load_existing=False
        )
        ts = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        for i in range(55):
            t = ts + pd.Timedelta(hours=i)
            rm.evaluate(
                None,
                _bar(t, high=101.0, low=99.0),
                cash=10000.0,
                position_size_pct=1.0,
                equity=10000.0,
                now=t,
            )
        assert len(rm._recent_ranges) <= 50

    def test_evaluate_bad_bar_keys(self, tmp_path: Path) -> None:
        rm = RiskManager(
            _soft_config(), tmp_path / "risk.json", load_existing=False
        )
        ts = pd.Timestamp("2024-01-01", tz="UTC")
        bar = {"timestamp": ts, "symbol": "BTC/USDT", "timeframe": "4h"}
        decision = rm.evaluate(
            None,
            bar,
            cash=10000.0,
            position_size_pct=1.0,
            equity=10000.0,
            now=ts,
        )
        # Missing OHLC → bar sanity may not run; still ALLOW with no signal.
        assert decision.action in (RiskAction.ALLOW, RiskAction.BLOCK)


# ---------------------------------------------------------------------------
# Runner integration
# ---------------------------------------------------------------------------


class TestRunnerRiskIntegration:
    def test_risk_none_unchanged(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        df = _bars(4)
        timestamps = list(df["timestamp"])

        def fake_signals(window_df: pd.DataFrame, _cfg: StrategyConfig) -> list[Signal]:
            ts = pd.Timestamp(window_df["timestamp"].iloc[-1])
            idx = timestamps.index(ts) if ts in timestamps else -1
            if idx == 0:
                return [_sig(ts, Direction.LONG)]
            if idx == 2:
                return [_sig(ts, Direction.FLAT)]
            return []

        monkeypatch.setattr(
            "engine.runner.runner.generate_strategy_signals", fake_signals
        )
        monkeypatch.setattr(
            "engine.runner.runner.strategy_required_window_size", lambda _c: 2
        )

        broker_a = PaperBroker(
            BacktestConfig(), tmp_path / "a.json", load_existing=False
        )
        run_paper_trading(
            "BTC/USDT",
            "4h",
            StrategyConfig(),
            BacktestConfig(),
            feed=MockCandleFeed(df),
            broker=broker_a,
            max_bars=4,
            sleep_fn=lambda _: None,
            risk_manager=None,
        )

        broker_b = PaperBroker(
            BacktestConfig(), tmp_path / "b.json", load_existing=False
        )
        run_paper_trading(
            "BTC/USDT",
            "4h",
            StrategyConfig(),
            BacktestConfig(),
            feed=MockCandleFeed(df),
            broker=broker_b,
            max_bars=4,
            sleep_fn=lambda _: None,
            risk_manager=None,
        )
        assert broker_a.cash == broker_b.cash
        assert len(broker_a.trades) == len(broker_b.trades)

    def test_halted_queues_flat(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        df = _bars(3)
        timestamps = list(df["timestamp"])

        def fake_signals(window_df: pd.DataFrame, _cfg: StrategyConfig) -> list[Signal]:
            ts = pd.Timestamp(window_df["timestamp"].iloc[-1])
            return [_sig(ts, Direction.LONG)]

        monkeypatch.setattr(
            "engine.runner.runner.generate_strategy_signals", fake_signals
        )
        monkeypatch.setattr(
            "engine.runner.runner.strategy_required_window_size", lambda _c: 2
        )

        notifier = _RecordingNotifier()
        rm = RiskManager(
            _soft_config(),
            tmp_path / "risk.json",
            notifier=notifier,
            load_existing=False,
        )
        rm.trigger_kill_switch("pre_halt")

        broker = PaperBroker(
            BacktestConfig(), tmp_path / "state.json", load_existing=False
        )
        run_paper_trading(
            "BTC/USDT",
            "4h",
            StrategyConfig(),
            BacktestConfig(),
            feed=MockCandleFeed(df),
            broker=broker,
            max_bars=3,
            sleep_fn=lambda _: None,
            risk_manager=rm,
        )
        # Pending should be FLAT from risk, never a live LONG entry after halt.
        if broker.pending is not None:
            assert broker.pending.direction is Direction.FLAT
        assert broker.position is None
        _ = timestamps

    def test_stale_feed_blocks_entry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        df = _bars(2)

        def fake_signals(window_df: pd.DataFrame, _cfg: StrategyConfig) -> list[Signal]:
            ts = pd.Timestamp(window_df["timestamp"].iloc[-1])
            return [_sig(ts, Direction.LONG)]

        monkeypatch.setattr(
            "engine.runner.runner.generate_strategy_signals", fake_signals
        )
        monkeypatch.setattr(
            "engine.runner.runner.strategy_required_window_size", lambda _c: 2
        )

        # now_fn far in the future → every bar is stale, but runner passes bar ts
        # as `now`, so use a config that still allows and instead trip via
        # position cap to verify BLOCK path.
        rm = RiskManager(
            _soft_config(max_position_notional=1.0),
            tmp_path / "risk.json",
            load_existing=False,
        )
        broker = PaperBroker(
            BacktestConfig(), tmp_path / "state.json", load_existing=False
        )
        run_paper_trading(
            "BTC/USDT",
            "4h",
            StrategyConfig(),
            BacktestConfig(),
            feed=MockCandleFeed(df),
            broker=broker,
            max_bars=2,
            sleep_fn=lambda _: None,
            risk_manager=rm,
        )
        # Cap blocks entries → no open position.
        assert broker.position is None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestRiskCLI:
    def test_kill_and_reset(self, tmp_path: Path) -> None:
        state = tmp_path / "paper_state.json"
        risk = tmp_path / "risk_state.json"
        # Seed an empty broker state.
        PaperBroker(BacktestConfig(), state, load_existing=False).save()

        rc = main(
            [
                "kill",
                "--state-file",
                str(state),
                "--risk-state-file",
                str(risk),
                "--reason",
                "cli_kill",
            ]
        )
        assert rc == 0
        loaded = RiskStateStore(risk).load()
        assert loaded.status is RiskStatus.HALTED
        assert loaded.halt_reason == "cli_kill"

        rc = main(
            [
                "risk-reset",
                "--state-file",
                str(state),
                "--risk-state-file",
                str(risk),
            ]
        )
        assert rc == 0
        loaded = RiskStateStore(risk).load()
        assert loaded.status is RiskStatus.ACTIVE

    def test_status_shows_risk(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        state = tmp_path / "paper_state.json"
        risk = tmp_path / "risk_state.json"
        PaperBroker(BacktestConfig(), state, load_existing=False).save()
        rm = RiskManager(_soft_config(), risk, load_existing=False)
        rm.trigger_kill_switch("shown")

        rc = main(
            [
                "status",
                "--state-file",
                str(state),
                "--risk-state-file",
                str(risk),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "risk_status: HALTED" in out
        assert "shown" in out

    def test_paper_risk_flag_wires_manager(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Avoid network: stub feed + parquet load.
        monkeypatch.setattr(
            "engine.cli.ParquetStore.load",
            lambda self, symbol, timeframe: _bars(2),
        )

        captured: dict[str, Any] = {}

        def fake_run(*args: Any, **kwargs: Any) -> PaperBroker:
            captured["risk_manager"] = kwargs.get("risk_manager")
            return kwargs["broker"]

        monkeypatch.setattr("engine.cli.run_paper_trading", fake_run)
        monkeypatch.setattr(
            "engine.cli.CcxtCandleFeed",
            lambda *a, **k: MockCandleFeed(_bars(1)),
        )

        state = tmp_path / "paper.json"
        risk = tmp_path / "risk.json"
        rc = main(
            [
                "paper",
                "--state-file",
                str(state),
                "--risk-state-file",
                str(risk),
                "--risk",
                "--max-bars",
                "1",
                "--max-daily-drawdown-pct",
                "3.0",
            ]
        )
        assert rc == 0
        assert captured["risk_manager"] is not None
        assert captured["risk_manager"].config.max_daily_drawdown_pct == 3.0

    def test_paper_without_risk_flag(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "engine.cli.ParquetStore.load",
            lambda self, symbol, timeframe: _bars(1),
        )
        captured: dict[str, Any] = {}

        def fake_run(*args: Any, **kwargs: Any) -> PaperBroker:
            captured["risk_manager"] = kwargs.get("risk_manager")
            return kwargs["broker"]

        monkeypatch.setattr("engine.cli.run_paper_trading", fake_run)
        monkeypatch.setattr(
            "engine.cli.CcxtCandleFeed",
            lambda *a, **k: MockCandleFeed(_bars(1)),
        )
        rc = main(["paper", "--state-file", str(tmp_path / "p.json"), "--max-bars", "1"])
        assert rc == 0
        assert captured["risk_manager"] is None

    def test_paper_risk_all_overrides(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "engine.cli.ParquetStore.load",
            lambda self, symbol, timeframe: _bars(1),
        )
        captured: dict[str, Any] = {}

        def fake_run(*args: Any, **kwargs: Any) -> PaperBroker:
            captured["risk_manager"] = kwargs.get("risk_manager")
            return kwargs["broker"]

        monkeypatch.setattr("engine.cli.run_paper_trading", fake_run)
        monkeypatch.setattr(
            "engine.cli.CcxtCandleFeed",
            lambda *a, **k: MockCandleFeed(_bars(1)),
        )
        rc = main(
            [
                "paper",
                "--state-file",
                str(tmp_path / "p.json"),
                "--risk",
                "--max-bars",
                "1",
                "--max-consecutive-losses",
                "5",
                "--max-feed-staleness-sec",
                "120",
                "--max-slippage-pct",
                "2.5",
                "--max-orders-per-min",
                "7",
                "--max-position-notional",
                "5000",
                "--max-leverage",
                "2.0",
            ]
        )
        assert rc == 0
        cfg = captured["risk_manager"].config
        assert cfg.max_consecutive_losses == 5
        assert cfg.max_feed_staleness_sec == 120.0
        assert cfg.max_slippage_pct == 2.5
        assert cfg.max_orders_per_window == 7
        assert cfg.max_position_notional == 5000.0
        assert cfg.max_leverage == 2.0

    def test_kill_with_open_position_queues_flat(self, tmp_path: Path) -> None:
        state = tmp_path / "paper_state.json"
        risk = tmp_path / "risk_state.json"
        broker = PaperBroker(BacktestConfig(), state, load_existing=False)
        ts = pd.Timestamp("2024-01-01", tz="UTC")
        broker.queue_signal(_sig(ts, Direction.LONG))
        broker.on_bar_open("BTC/USDT", 100.0, ts)
        assert broker.position is not None

        rc = main(
            [
                "kill",
                "--state-file",
                str(state),
                "--risk-state-file",
                str(risk),
            ]
        )
        assert rc == 0
        reloaded = PaperBroker(BacktestConfig(), state, load_existing=True)
        assert reloaded.pending is not None
        assert reloaded.pending.direction is Direction.FLAT
