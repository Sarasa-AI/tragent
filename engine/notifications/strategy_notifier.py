"""Per-strategy Telegram alerting — every notification names its owner.

The problem
-----------
``notify_kill_switch(symbol, reason)`` and the bare ``"Bot Shutting Down"``
message were adequate for one strategy in one process. With Architecture C and
Architecture D both trading ETH/USDT, "Position Closed — ETH/USDT" identifies
neither the strategy that closed it nor the architecture whose rules decided to.
An operator reading that alert cannot tell which kill switch to pull.

Every alert emitted through ``StrategyNotifier`` therefore carries the strategy's
identity: ``strategy_id``, ``architecture``, ``symbol``, ``timeframe``, the
event, the current state, the reason, a timestamp, and any risk context the call
site has. Genuinely portfolio-wide events go through ``PortfolioNotifier``, which
is explicitly labelled as such — the only place a global message is legitimate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol, runtime_checkable

import pandas as pd

logger = logging.getLogger(__name__)


@runtime_checkable
class MessageTransport(Protocol):
    """Anything that can deliver a formatted message string."""

    def send_message(self, text: str) -> None: ...


class AlertEvent(str, Enum):
    """Event taxonomy for strategy alerts."""

    STARTED = "STARTED"
    STOPPED = "STOPPED"
    STATE_CHANGE = "STATE_CHANGE"
    ENTRY = "ENTRY"
    PARTIAL_TP = "PARTIAL_TP"
    EXIT = "EXIT"
    KILL_SWITCH = "KILL_SWITCH"
    RISK_REJECTED = "RISK_REJECTED"
    ERROR = "ERROR"
    HEARTBEAT = "HEARTBEAT"


_EVENT_EMOJI: dict[AlertEvent, str] = {
    AlertEvent.STARTED: "🚀",
    AlertEvent.STOPPED: "🛑",
    AlertEvent.STATE_CHANGE: "🔁",
    AlertEvent.ENTRY: "🟢",
    AlertEvent.PARTIAL_TP: "💰",
    AlertEvent.EXIT: "🏁",
    AlertEvent.KILL_SWITCH: "⚠️",
    AlertEvent.RISK_REJECTED: "⛔",
    AlertEvent.ERROR: "❗",
    AlertEvent.HEARTBEAT: "❤️",
}


@dataclass(frozen=True)
class StrategyIdentity:
    """Immutable owner tag attached to every alert."""

    strategy_id: str
    architecture: str
    symbol: str
    timeframe: str

    def prefix(self) -> str:
        return f"{self.strategy_id} ({self.symbol} {self.timeframe})"


@dataclass(frozen=True)
class StrategyAlert:
    """One fully attributed alert.

    ``render()`` produces the Telegram Markdown body. ``summary()`` produces the
    single-line form used in logs and asserted by tests, e.g.
    ``"Architecture-D-ETH stopped: connection timeout"``.
    """

    identity: StrategyIdentity
    event: AlertEvent
    state: str
    reason: str = ""
    timestamp: pd.Timestamp | None = None
    risk: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        verb = {
            AlertEvent.STOPPED: "stopped",
            AlertEvent.STARTED: "started",
            AlertEvent.KILL_SWITCH: "kill switch engaged",
            AlertEvent.RISK_REJECTED: "order rejected by portfolio risk",
            AlertEvent.ERROR: "error",
            AlertEvent.ENTRY: "entered",
            AlertEvent.EXIT: "exited",
            AlertEvent.PARTIAL_TP: "took partial profit",
            AlertEvent.STATE_CHANGE: "state change",
            AlertEvent.HEARTBEAT: "heartbeat",
        }[self.event]
        tail = f": {self.reason}" if self.reason else ""
        return f"{self.identity.strategy_id} {verb}{tail}"

    def render(self) -> str:
        emoji = _EVENT_EMOJI.get(self.event, "ℹ️")
        stamp = self.timestamp if self.timestamp is not None else pd.Timestamp.now(
            tz="UTC"
        )
        lines = [
            f"{emoji} *{self.event.value}* — `{self.identity.strategy_id}`",
            f"Architecture: `{self.identity.architecture}`",
            f"Symbol: `{self.identity.symbol}`  Timeframe: `{self.identity.timeframe}`",
            f"State: `{self.state}`",
        ]
        if self.reason:
            lines.append(f"Reason: `{self.reason}`")
        for key, value in self.details.items():
            lines.append(f"{key}: `{value}`")
        if self.risk:
            lines.append("Risk:")
            for key, value in self.risk.items():
                lines.append(f"  · {key}: `{value}`")
        lines.append(f"Time: `{stamp}`")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.identity.strategy_id,
            "architecture": self.identity.architecture,
            "symbol": self.identity.symbol,
            "timeframe": self.identity.timeframe,
            "event": self.event.value,
            "state": self.state,
            "reason": self.reason,
            "timestamp": str(self.timestamp) if self.timestamp is not None else None,
            "risk": dict(self.risk),
            "details": dict(self.details),
        }


class StrategyNotifier:
    """Alert channel bound to exactly one strategy.

    Construct one per strategy and share the underlying transport. The identity
    is baked in at construction, so no call site can emit an unattributed alert
    through this object.
    """

    def __init__(
        self,
        transport: MessageTransport | None,
        identity: StrategyIdentity,
        *,
        state_provider: Callable[[], str] | None = None,
        now_fn: Callable[[], pd.Timestamp] | None = None,
    ) -> None:
        self.transport = transport
        self.identity = identity
        self._state_provider = state_provider
        self._now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))
        #: Every alert sent, in order — used by tests and post-mortems.
        self.sent: list[StrategyAlert] = []

    # ------------------------------------------------------------------

    def _state(self, override: str | None) -> str:
        if override is not None:
            return override
        if self._state_provider is not None:
            try:
                return str(self._state_provider())
            except Exception:  # noqa: BLE001 — never fail an alert on state read
                logger.debug("state_provider raised; falling back to UNKNOWN")
        return "UNKNOWN"

    def emit(self, alert: StrategyAlert) -> StrategyAlert:
        """Record and deliver an alert. Delivery failures never propagate."""
        self.sent.append(alert)
        logger.info("alert %s | %s", alert.summary(), alert.event.value)
        if self.transport is None:
            return alert
        try:
            self.transport.send_message(alert.render())
        except Exception as exc:  # noqa: BLE001 — alerting must not break trading
            logger.warning(
                "%s: alert delivery failed (%s): %s",
                self.identity.strategy_id,
                alert.event.value,
                exc,
            )
        return alert

    def alert(
        self,
        event: AlertEvent,
        *,
        reason: str = "",
        state: str | None = None,
        risk: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
    ) -> StrategyAlert:
        return self.emit(
            StrategyAlert(
                identity=self.identity,
                event=event,
                state=self._state(state),
                reason=reason,
                timestamp=pd.Timestamp(self._now_fn()),
                risk=dict(risk or {}),
                details=dict(details or {}),
            )
        )

    # ------------------------------------------------------------------
    # Typed helpers
    # ------------------------------------------------------------------

    def notify_started(self, *, reason: str = "", **details: Any) -> StrategyAlert:
        return self.alert(AlertEvent.STARTED, reason=reason, details=details)

    def notify_stopped(
        self,
        reason: str,
        *,
        state: str | None = None,
        risk: dict[str, Any] | None = None,
        **details: Any,
    ) -> StrategyAlert:
        """``Architecture-D-ETH stopped: connection timeout``."""
        return self.alert(
            AlertEvent.STOPPED, reason=reason, state=state, risk=risk, details=details
        )

    def notify_state_change(
        self,
        from_state: str,
        to_state: str,
        *,
        reason: str = "",
    ) -> StrategyAlert:
        return self.alert(
            AlertEvent.STATE_CHANGE,
            reason=reason,
            state=to_state,
            details={"from": from_state, "to": to_state},
        )

    def notify_entry(
        self,
        *,
        side: str,
        qty: Any,
        price: Any,
        stop_price: Any = None,
        risk: dict[str, Any] | None = None,
    ) -> StrategyAlert:
        details: dict[str, Any] = {"Side": str(side).upper(), "Qty": qty, "Price": price}
        if stop_price is not None:
            details["Stop"] = stop_price
        return self.alert(AlertEvent.ENTRY, risk=risk, details=details)

    def notify_partial_tp(
        self,
        *,
        realized_pnl: Any,
        remaining_qty: Any,
        risk: dict[str, Any] | None = None,
    ) -> StrategyAlert:
        return self.alert(
            AlertEvent.PARTIAL_TP,
            risk=risk,
            details={"Realized PnL": realized_pnl, "Remaining Qty": remaining_qty},
        )

    def notify_exit(
        self,
        *,
        total_pnl: Any,
        reason: str,
        risk: dict[str, Any] | None = None,
    ) -> StrategyAlert:
        return self.alert(
            AlertEvent.EXIT, reason=reason, risk=risk, details={"PnL": total_pnl}
        )

    def notify_kill_switch(
        self,
        reason: str,
        *,
        scope: str = "strategy",
        risk: dict[str, Any] | None = None,
    ) -> StrategyAlert:
        return self.alert(
            AlertEvent.KILL_SWITCH, reason=reason, risk=risk, details={"Scope": scope}
        )

    def notify_risk_rejected(
        self,
        decision: Any,
        *,
        reason: str | None = None,
    ) -> StrategyAlert:
        """Attribute a portfolio-risk denial to the strategy that requested it."""
        risk: dict[str, Any] = {}
        for attr, label in (
            ("requested_notional", "requested_notional"),
            ("projected_total", "projected_total_exposure"),
            ("limit", "global_limit"),
            ("equity", "portfolio_equity"),
        ):
            value = getattr(decision, attr, None)
            if value is not None:
                risk[label] = round(float(value), 4)
        code = getattr(decision, "code", None)
        if code is not None:
            risk["code"] = getattr(code, "value", str(code))
        exposures = getattr(decision, "per_strategy_exposure", None)
        if exposures:
            risk["per_strategy_exposure"] = {
                k: round(float(v), 4) for k, v in exposures.items()
            }
        return self.alert(
            AlertEvent.RISK_REJECTED,
            reason=reason or str(getattr(decision, "reason", "risk limit exceeded")),
            risk=risk,
        )

    def notify_error(
        self,
        reason: str,
        *,
        state: str | None = None,
        **details: Any,
    ) -> StrategyAlert:
        return self.alert(
            AlertEvent.ERROR, reason=reason, state=state, details=details
        )

    # ------------------------------------------------------------------
    # FSM bridge (engine.notifications.TransitionNotifier shape)
    # ------------------------------------------------------------------

    def on_fsm_transition(
        self,
        position: Any,
        from_state: Any,
        to_state: Any,
        reason: str = "",
    ) -> None:
        """Adapter so a position FSM can emit attributed transitions."""
        self.notify_state_change(
            getattr(from_state, "value", str(from_state)),
            getattr(to_state, "value", str(to_state)),
            reason=reason,
        )


class PortfolioNotifier:
    """Channel for events that genuinely concern the whole portfolio.

    Kept separate from ``StrategyNotifier`` so that a global message is always a
    deliberate choice. Messages are explicitly labelled ``PORTFOLIO`` and list
    the strategies affected, so "everything stopped" can never be confused with
    "one strategy stopped".
    """

    def __init__(
        self,
        transport: MessageTransport | None,
        *,
        now_fn: Callable[[], pd.Timestamp] | None = None,
    ) -> None:
        self.transport = transport
        self._now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))
        self.sent: list[str] = []

    def emit(self, text: str) -> str:
        self.sent.append(text)
        logger.info("portfolio alert: %s", text.splitlines()[0] if text else "")
        if self.transport is not None:
            try:
                self.transport.send_message(text)
            except Exception as exc:  # noqa: BLE001
                logger.warning("portfolio alert delivery failed: %s", exc)
        return text

    def notify(
        self,
        event: str,
        reason: str,
        *,
        strategies: list[str] | None = None,
        risk: dict[str, Any] | None = None,
    ) -> str:
        lines = [
            f"🌐 *PORTFOLIO {event}*",
            f"Reason: `{reason}`",
        ]
        if strategies:
            lines.append(f"Strategies affected ({len(strategies)}):")
            for sid in strategies:
                lines.append(f"  · `{sid}`")
        if risk:
            lines.append("Risk:")
            for key, value in risk.items():
                lines.append(f"  · {key}: `{value}`")
        lines.append(f"Time: `{pd.Timestamp(self._now_fn())}`")
        return self.emit("\n".join(lines))


def identity_from_settings(settings: Any) -> StrategyIdentity:
    """Build a ``StrategyIdentity`` from ``StrategySettings``."""
    return StrategyIdentity(
        strategy_id=settings.strategy_id,
        architecture=settings.architecture,
        symbol=settings.symbol,
        timeframe=settings.timeframe,
    )


__all__ = [
    "AlertEvent",
    "MessageTransport",
    "PortfolioNotifier",
    "StrategyAlert",
    "StrategyIdentity",
    "StrategyNotifier",
    "identity_from_settings",
]
