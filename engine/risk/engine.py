"""Portfolio-level risk engine: drawdown, position caps, loss cooldown, kill-switch."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from engine.backtest.types import Trade
from engine.risk.config import RiskConfig
from engine.risk.state import RiskState, RiskStatus
from engine.signals.types import Direction, Signal


class RiskAction(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    FLATTEN = "FLATTEN"


@dataclass(frozen=True)
class RiskVerdict:
    action: RiskAction
    reason: str


def utc_day_anchor(ts: pd.Timestamp) -> str:
    """Return YYYY-MM-DD in UTC for daily drawdown resets."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.strftime("%Y-%m-%d")


def _ensure_utc(ts: pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def is_entry_signal(signal: Signal | None) -> bool:
    if signal is None:
        return False
    if signal.direction is Direction.FLAT or signal.strength == 0.0:
        return False
    return True


class RiskEngine:
    """Portfolio risk checks that mutate :class:`RiskState`."""

    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    def on_fills(
        self,
        state: RiskState,
        trades: list[Trade],
        *,
        equity: float,
        now: pd.Timestamp,
    ) -> list[str]:
        """Update loss streak / cooldown from newly closed trades.

        Returns event reason strings for any state transitions.
        """
        events: list[str] = []
        cfg = self.config

        if state.initial_equity is None:
            state.initial_equity = float(equity)

        for trade in trades:
            if trade.net_pnl < 0:
                state.consecutive_losses += 1
            else:
                state.consecutive_losses = 0

            if (
                cfg.max_consecutive_losses is not None
                and state.consecutive_losses >= cfg.max_consecutive_losses
                and state.status is RiskStatus.ACTIVE
            ):
                until = _ensure_utc(now) + pd.Timedelta(hours=cfg.cooldown_hours)
                state.status = RiskStatus.COOLDOWN
                state.cooldown_until = until
                state.halt_reason = (
                    f"consecutive_losses:{state.consecutive_losses}"
                )
                events.append(state.halt_reason)

        # Expire cooldown if wall/bar time has passed.
        now_utc = _ensure_utc(now)
        if (
            state.status is RiskStatus.COOLDOWN
            and state.cooldown_until is not None
            and now_utc >= _ensure_utc(state.cooldown_until)
        ):
            state.status = RiskStatus.ACTIVE
            state.cooldown_until = None
            state.halt_reason = None
            state.consecutive_losses = 0
            events.append("cooldown_expired")

        return events

    def check_daily_drawdown(
        self,
        state: RiskState,
        *,
        equity: float,
        now: pd.Timestamp,
    ) -> RiskVerdict | None:
        """Track peak equity per UTC day; halt on breach.

        Returns a FLATTEN verdict when the daily drawdown limit is hit,
        otherwise ``None``.
        """
        cfg = self.config
        if cfg.max_daily_drawdown_pct is None:
            return None

        anchor = utc_day_anchor(now)
        if state.daily_anchor_utc != anchor:
            state.daily_anchor_utc = anchor
            state.daily_peak_equity = float(equity)
            # Daily halt from a prior UTC day expires at midnight.
            if (
                state.status is RiskStatus.HALTED
                and state.halt_reason
                and state.halt_reason.startswith("daily_drawdown")
            ):
                state.status = RiskStatus.ACTIVE
                state.halt_reason = None

        if state.status is RiskStatus.HALTED:
            return RiskVerdict(RiskAction.FLATTEN, state.halt_reason or "halted")

        peak = state.daily_peak_equity
        if peak is None or equity > peak:
            state.daily_peak_equity = float(equity)
            peak = float(equity)

        if peak <= 0:
            return None

        drawdown_pct = ((peak - equity) / peak) * 100.0
        if drawdown_pct >= cfg.max_daily_drawdown_pct:
            state.status = RiskStatus.HALTED
            limit = cfg.max_daily_drawdown_pct
            state.halt_reason = f"daily_drawdown:{drawdown_pct:.2f}%>={limit}%"
            return RiskVerdict(RiskAction.FLATTEN, state.halt_reason)

        return None

    def check_position_cap(
        self,
        state: RiskState,
        signal: Signal | None,
        *,
        cash: float,
        position_size_pct: float,
        mark_price: float | None = None,
    ) -> RiskVerdict | None:
        """Reject entries that would exceed notional or leverage caps."""
        _ = state
        if not is_entry_signal(signal):
            return None

        cfg = self.config
        estimated_notional = float(cash) * float(position_size_pct)

        if cfg.max_position_notional is not None:
            if estimated_notional > cfg.max_position_notional:
                return RiskVerdict(
                    RiskAction.BLOCK,
                    (
                        f"max_position_notional:{estimated_notional:.4f}"
                        f">{cfg.max_position_notional}"
                    ),
                )

        if cfg.max_leverage is not None and cash > 0:
            # Spot-like leverage: notional / cash. With position_size_pct <= 1
            # this is usually fine; still enforce the configured cap.
            leverage = estimated_notional / float(cash)
            if leverage > cfg.max_leverage + 1e-12:
                return RiskVerdict(
                    RiskAction.BLOCK,
                    f"max_leverage:{leverage:.4f}>{cfg.max_leverage}",
                )

        _ = mark_price  # reserved for live mark-based sizing
        return None

    def trigger_kill_switch(
        self,
        state: RiskState,
        reason: str = "kill_switch",
    ) -> RiskVerdict:
        state.status = RiskStatus.HALTED
        state.halt_reason = reason
        return RiskVerdict(RiskAction.FLATTEN, reason)

    def reset(self, state: RiskState, reason: str = "manual_reset") -> None:
        state.status = RiskStatus.ACTIVE
        state.halt_reason = None
        state.cooldown_until = None
        state.consecutive_losses = 0
        state.recent_order_timestamps.clear()
        _ = reason

    def evaluate_status(
        self,
        state: RiskState,
        signal: Signal | None,
        *,
        now: pd.Timestamp,
    ) -> RiskVerdict | None:
        """Gate on HALTED / COOLDOWN. Exits (FLAT) always allowed."""
        if state.status is RiskStatus.HALTED:
            return RiskVerdict(
                RiskAction.FLATTEN,
                state.halt_reason or "halted",
            )

        if state.status is RiskStatus.COOLDOWN:
            until = state.cooldown_until
            now_utc = _ensure_utc(now)
            if until is not None and now_utc < _ensure_utc(until):
                if is_entry_signal(signal):
                    return RiskVerdict(
                        RiskAction.BLOCK,
                        state.halt_reason or "cooldown",
                    )
                return None
            # Expired — clear.
            state.status = RiskStatus.ACTIVE
            state.cooldown_until = None
            state.halt_reason = None
            state.consecutive_losses = 0

        return None
