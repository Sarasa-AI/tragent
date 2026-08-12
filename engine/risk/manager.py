"""RiskManager facade: orchestrates engine, breakers, reconciler, and alerts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from engine.backtest.types import Trade
from engine.risk.breakers import CircuitBreaker
from engine.risk.config import RiskConfig
from engine.risk.engine import (
    RiskAction,
    RiskEngine,
    RiskVerdict,
)
from engine.risk.reconcile import Discrepancy, PaperReconciler, StateReconciler
from engine.risk.state import RiskState, RiskStateStore, RiskStatus
from engine.runner.notifier import BaseNotifier
from engine.signals.types import Direction, Signal


def format_risk_alert(
    event: str,
    reason: str,
    *,
    status: str,
    equity: float | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Format a risk event as Telegram Markdown."""
    lines = [
        f"⚠️ *Risk Alert* — `{event}`",
        f"Status: `{status}`",
        f"Reason: `{reason}`",
    ]
    if equity is not None:
        lines.append(f"Equity: `{equity:.4f}`")
    if extra:
        for key, value in extra.items():
            lines.append(f"{key}: `{value}`")
    return "\n".join(lines)


@dataclass(frozen=True)
class RiskDecision:
    action: RiskAction
    reason: str
    signal: Signal | None = None


def make_flat_signal(
    template: Signal | None,
    *,
    symbol: str,
    timeframe: str,
    timestamp: pd.Timestamp,
    reason: str,
) -> Signal:
    if template is not None:
        return Signal(
            timestamp=template.timestamp,
            symbol=template.symbol,
            timeframe=template.timeframe,
            direction=Direction.FLAT,
            strength=0.0,
            reason=reason,
            indicator_snapshot=dict(template.indicator_snapshot),
        )
    return Signal(
        timestamp=pd.Timestamp(timestamp),
        symbol=symbol,
        timeframe=timeframe,
        direction=Direction.FLAT,
        strength=0.0,
        reason=reason,
        indicator_snapshot={},
    )


class RiskManager:
    """Facade wrapping portfolio risk + circuit breakers + reconciliation."""

    def __init__(
        self,
        config: RiskConfig | None = None,
        state_path: str | Path | None = None,
        *,
        notifier: BaseNotifier | None = None,
        reconciler: StateReconciler | None = None,
        now_fn: Callable[[], pd.Timestamp] | None = None,
        load_existing: bool = True,
    ) -> None:
        self.config = config or RiskConfig()
        self.store = RiskStateStore(state_path or "data/risk_state.json")
        self.engine = RiskEngine(self.config)
        self.breaker = CircuitBreaker(self.config, now_fn=now_fn)
        self.reconciler = reconciler
        self.notifier = notifier
        self.now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))
        self._recent_ranges: list[float] = []

        if load_existing:
            self.state = self.store.load()
        else:
            self.state = RiskState()

    def save(self) -> None:
        self.store.save(self.state)

    def reload(self) -> None:
        """Pick up external kill/reset written by another process."""
        self.state = self.store.reload()

    def _notify(self, event: str, reason: str, *, equity: float | None = None) -> None:
        if self.notifier is None:
            return
        try:
            msg = format_risk_alert(
                event,
                reason,
                status=self.state.status.value,
                equity=equity,
            )
            self.notifier.notify_message(msg)
        except Exception:
            # Never let notification failures halt trading.
            pass

    def on_fills(
        self,
        trades: list[Trade],
        *,
        equity: float,
        now: pd.Timestamp | None = None,
    ) -> list[str]:
        wall = pd.Timestamp(now) if now is not None else pd.Timestamp(self.now_fn())
        events = self.engine.on_fills(
            self.state, trades, equity=equity, now=wall
        )
        for event in events:
            if event == "cooldown_expired":
                self._notify("Cooldown Expired", event, equity=equity)
            else:
                self._notify("Consecutive Loss Cooldown", event, equity=equity)
        self.save()
        return events

    def evaluate(
        self,
        signal: Signal | None,
        bar: dict[str, Any],
        *,
        cash: float,
        position_size_pct: float,
        equity: float,
        initial_capital: float | None = None,
        signal_price: float | None = None,
        now: pd.Timestamp | None = None,
        broker_status: dict[str, Any] | None = None,
    ) -> RiskDecision:
        """Run all risk checks; return ALLOW / BLOCK / FLATTEN decision."""
        self.reload()
        wall = pd.Timestamp(now) if now is not None else pd.Timestamp(self.now_fn())
        if wall.tzinfo is None:
            wall = wall.tz_localize("UTC")

        if self.state.initial_equity is None:
            self.state.initial_equity = float(
                initial_capital if initial_capital is not None else equity
            )

        symbol = str(bar.get("symbol", ""))
        timeframe = str(bar.get("timeframe", ""))
        ts = pd.Timestamp(bar["timestamp"])

        # Track bar ranges for sanity checks.
        try:
            high = float(bar["high"])
            low = float(bar["low"])
            if high >= low > 0:
                self._recent_ranges.append(high - low)
                if len(self._recent_ranges) > 50:
                    self._recent_ranges = self._recent_ranges[-50:]
        except (TypeError, ValueError, KeyError):
            pass

        def _flatten(reason: str, event: str) -> RiskDecision:
            flat = make_flat_signal(
                signal,
                symbol=symbol,
                timeframe=timeframe,
                timestamp=ts,
                reason=f"risk:{reason}",
            )
            self._notify(event, reason, equity=equity)
            self.save()
            return RiskDecision(RiskAction.FLATTEN, reason, flat)

        def _block(reason: str, event: str) -> RiskDecision:
            self._notify(event, reason, equity=equity)
            self.save()
            return RiskDecision(RiskAction.BLOCK, reason, None)

        # 0) Daily drawdown (also advances UTC day / expires prior-day halt)
        self.engine.check_daily_drawdown(self.state, equity=equity, now=wall)

        # 1) Kill / halt / cooldown status
        status_verdict = self.engine.evaluate_status(
            self.state, signal, now=wall
        )
        if status_verdict is not None:
            if status_verdict.action is RiskAction.FLATTEN:
                event = (
                    "Daily Drawdown Hit"
                    if (self.state.halt_reason or "").startswith("daily_drawdown")
                    else "Kill-Switch / Halted"
                )
                return _flatten(status_verdict.reason, event)
            return _block(status_verdict.reason, "Cooldown Block")

        # 2) Equity floor (total drawdown)
        floor = self.breaker.check_equity_floor(self.state, equity=equity)
        if floor is not None:
            return _flatten(floor.reason, "Equity Floor Hit")

        # 3) Bar sanity
        sanity = self.breaker.check_bar_sanity(
            bar, recent_ranges=list(self._recent_ranges[:-1]) or None
        )
        if sanity is not None:
            return _block(sanity.reason, "Bar Sanity Guard")

        # 4) Stale feed
        stale = self.breaker.check_stale_feed(bar, now=wall)
        if stale is not None:
            return _block(stale.reason, "Stale Feed Guard")

        # 5) Slippage
        slip = self.breaker.check_slippage(
            signal, bar, signal_price=signal_price
        )
        if slip is not None:
            return _block(slip.reason, "Max Slippage Guard")

        # 6) Position / leverage cap
        cap = self.engine.check_position_cap(
            self.state,
            signal,
            cash=cash,
            position_size_pct=position_size_pct,
        )
        if cap is not None:
            return _block(cap.reason, "Position Cap")

        # 7) Order rate limiter (only counts if we would allow)
        rate = self.breaker.check_order_rate(self.state, signal, now=wall)
        if rate is not None:
            return _flatten(rate.reason, "Circuit Breaker Tripped")

        # 8) Optional reconciliation
        if self.reconciler is not None and broker_status is not None:
            issues = self.reconciler.reconcile(
                broker_status, config=self.config
            )
            if issues:
                reason = "; ".join(d.message for d in issues)
                self.state.status = RiskStatus.HALTED
                self.state.halt_reason = f"reconcile:{reason}"
                return _flatten(self.state.halt_reason, "State Reconciliation Mismatch")

        self.save()
        return RiskDecision(RiskAction.ALLOW, "ok", signal)

    def trigger_kill_switch(self, reason: str = "kill_switch") -> RiskVerdict:
        verdict = self.engine.trigger_kill_switch(self.state, reason=reason)
        self._notify("Kill-Switch Triggered", reason)
        self.save()
        return verdict

    def reset(self, reason: str = "manual_reset") -> None:
        self.engine.reset(self.state, reason=reason)
        self._notify("Risk Reset", reason)
        self.save()

    def reconcile_now(
        self,
        broker_status: dict[str, Any],
        *,
        external: dict[str, Any] | None = None,
    ) -> list[Discrepancy]:
        if self.reconciler is None:
            return []
        issues = self.reconciler.reconcile(
            broker_status, config=self.config, external=external
        )
        if issues:
            reason = "; ".join(d.message for d in issues)
            self.state.status = RiskStatus.HALTED
            self.state.halt_reason = f"reconcile:{reason}"
            self._notify("State Reconciliation Mismatch", reason)
            self.save()
        return issues


def default_risk_state_path(paper_state_path: str | Path) -> Path:
    """Derive ``risk_state.json`` beside the paper broker state file."""
    path = Path(paper_state_path)
    return path.with_name("risk_state.json")
