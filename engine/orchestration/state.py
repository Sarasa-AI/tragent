"""Per-strategy runtime state. There is deliberately no global state object.

The previous heartbeat logged a single ``state=FLAT`` for the whole process.
With two strategies running concurrently that line is worse than useless: it
cannot say *which* strategy is flat, and any code reading it would be reading
one strategy's state while acting on another's. Every state value here is owned
by exactly one ``StrategyRuntimeState`` instance, keyed by ``strategy_id``, and
every log line and alert derived from it names its owner.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import pandas as pd


class StrategyState(str, Enum):
    """Lifecycle of one strategy instance.

    Distinct from ``PositionState``: a strategy can be ``ERROR`` or ``STOPPED``
    while holding no position at all, and the orchestrator needs to distinguish
    "flat and healthy" from "flat because it was killed".
    """

    INITIALIZING = "INITIALIZING"
    FLAT = "FLAT"
    PENDING_ENTRY = "PENDING_ENTRY"
    LONG = "LONG"
    SHORT = "SHORT"
    PARTIALLY_CLOSED = "PARTIALLY_CLOSED"
    PENDING_EXIT = "PENDING_EXIT"
    ERROR = "ERROR"
    STOPPED = "STOPPED"

    def is_terminal(self) -> bool:
        """``STOPPED`` is terminal; ``ERROR`` is recoverable by design."""
        return self is StrategyState.STOPPED

    def has_exposure(self) -> bool:
        return self in _EXPOSED_STATES


_EXPOSED_STATES = frozenset(
    {
        StrategyState.PENDING_ENTRY,
        StrategyState.LONG,
        StrategyState.SHORT,
        StrategyState.PARTIALLY_CLOSED,
        StrategyState.PENDING_EXIT,
    }
)


class KillSwitchEngaged(RuntimeError):
    """Raised when a strategy is asked to act after its kill switch fired."""


@dataclass
class StrategyKillSwitch:
    """One strategy's independent stop control.

    Independence is the point: engaging Architecture D's switch must not stop
    Architecture C. Portfolio-wide stops exist, but they are an explicit fan-out
    performed by the risk manager / orchestrator (``scope="portfolio"``), never a
    side effect of one strategy failing.
    """

    strategy_id: str
    _engaged: bool = field(default=False, repr=False)
    _reason: str = field(default="", repr=False)
    _scope: str = field(default="", repr=False)
    _engaged_at: pd.Timestamp | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def engaged(self) -> bool:
        with self._lock:
            return self._engaged

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    @property
    def scope(self) -> str:
        """``"strategy"`` or ``"portfolio"`` — who decided to stop this one."""
        with self._lock:
            return self._scope

    @property
    def engaged_at(self) -> pd.Timestamp | None:
        with self._lock:
            return self._engaged_at

    def engage(
        self,
        reason: str,
        *,
        scope: str = "strategy",
        now: pd.Timestamp | None = None,
    ) -> bool:
        """Engage the switch. Returns ``False`` if it was already engaged.

        The first reason wins — a later portfolio-wide sweep must not overwrite
        the specific fault that stopped this strategy, because that fault is
        what an operator needs to read.
        """
        with self._lock:
            if self._engaged:
                return False
            self._engaged = True
            self._reason = reason
            self._scope = scope
            self._engaged_at = pd.Timestamp(now) if now is not None else pd.Timestamp.now(
                tz="UTC"
            )
            return True

    def reset(self) -> None:
        """Clear the switch (operator action; not used by failure paths)."""
        with self._lock:
            self._engaged = False
            self._reason = ""
            self._scope = ""
            self._engaged_at = None

    def require_clear(self) -> None:
        with self._lock:
            if self._engaged:
                raise KillSwitchEngaged(
                    f"{self.strategy_id}: kill switch engaged "
                    f"({self._scope}) — {self._reason}"
                )


@dataclass
class StrategyRuntimeState:
    """Mutable per-strategy state with an owned identity on every read.

    ``snapshot()`` returns a plain dict that always carries ``strategy_id``,
    ``architecture``, ``symbol``, and ``timeframe``, so a metric or log line
    built from it cannot be mistaken for another strategy's.
    """

    strategy_id: str
    architecture: str
    symbol: str
    timeframe: str
    state: StrategyState = StrategyState.INITIALIZING
    previous_state: StrategyState | None = None
    last_reason: str = ""
    last_error: str | None = None
    exposure_notional: float = 0.0
    allocation_pct: float = 0.0
    open_position_id: str | None = None
    ticks: int = 0
    errors: int = 0
    transitions: int = 0
    updated_at: pd.Timestamp | None = None
    started_at: pd.Timestamp | None = None
    kill_switch: StrategyKillSwitch = field(init=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _observers: list[Callable[["StrategyRuntimeState", StrategyState, StrategyState, str], None]] = field(
        default_factory=list, repr=False
    )

    def __post_init__(self) -> None:
        self.kill_switch = StrategyKillSwitch(strategy_id=self.strategy_id)

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------

    def subscribe(
        self,
        observer: Callable[["StrategyRuntimeState", StrategyState, StrategyState, str], None],
    ) -> None:
        """Register a transition observer (alerting, metrics).

        Observers are called outside the lock with ``(state, old, new, reason)``.
        """
        with self._lock:
            self._observers.append(observer)

    def transition(
        self,
        new_state: StrategyState,
        *,
        reason: str = "",
        now: pd.Timestamp | None = None,
    ) -> bool:
        """Move to ``new_state``; returns ``False`` when already there.

        No transition table is enforced here — ``PositionStateMachine`` owns
        position legality. This tracks *strategy* lifecycle, which must be able
        to jump to ``ERROR`` or ``STOPPED`` from anywhere.
        """
        with self._lock:
            old = self.state
            if old is new_state:
                return False
            self.previous_state = old
            self.state = new_state
            self.last_reason = reason
            self.transitions += 1
            self.updated_at = (
                pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
            )
            if new_state is StrategyState.ERROR:
                self.errors += 1
                self.last_error = reason
            observers = list(self._observers)
        for observer in observers:
            observer(self, old, new_state, reason)
        return True

    def record_tick(self, now: pd.Timestamp | None = None) -> int:
        with self._lock:
            self.ticks += 1
            self.updated_at = (
                pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
            )
            return self.ticks

    def set_exposure(self, notional: float) -> None:
        with self._lock:
            self.exposure_notional = float(notional)

    def set_position(self, position_id: str | None) -> None:
        with self._lock:
            self.open_position_id = position_id

    def clear_error(self) -> None:
        with self._lock:
            self.last_error = None

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    @property
    def is_stopped(self) -> bool:
        with self._lock:
            return self.state.is_terminal()

    @property
    def has_exposure(self) -> bool:
        with self._lock:
            return self.state.has_exposure()

    def label(self) -> str:
        """Human-readable owner tag used as a log/alert prefix."""
        return f"{self.strategy_id}[{self.architecture}/{self.symbol}@{self.timeframe}]"

    def snapshot(self) -> dict[str, Any]:
        """Immutable view; always carries the owning strategy's identity."""
        with self._lock:
            return {
                "strategy_id": self.strategy_id,
                "architecture": self.architecture,
                "symbol": self.symbol,
                "timeframe": self.timeframe,
                "state": self.state.value,
                "previous_state": (
                    self.previous_state.value if self.previous_state else None
                ),
                "last_reason": self.last_reason,
                "last_error": self.last_error,
                "exposure_notional": self.exposure_notional,
                "allocation_pct": self.allocation_pct,
                "open_position_id": self.open_position_id,
                "ticks": self.ticks,
                "errors": self.errors,
                "transitions": self.transitions,
                "kill_switch_engaged": self.kill_switch.engaged,
                "kill_switch_reason": self.kill_switch.reason,
                "kill_switch_scope": self.kill_switch.scope,
                "updated_at": (
                    str(self.updated_at) if self.updated_at is not None else None
                ),
                "started_at": (
                    str(self.started_at) if self.started_at is not None else None
                ),
            }


__all__ = [
    "KillSwitchEngaged",
    "StrategyKillSwitch",
    "StrategyRuntimeState",
    "StrategyState",
]
