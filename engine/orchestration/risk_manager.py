"""Central portfolio-level risk manager: aggregate exposure gate for all strategies.

The problem it solves
---------------------
Each strategy sizes its own position against its own equity slice. Nothing in
that arrangement knows what the *portfolio* is carrying. Two strategies each
sizing "1% risk, 40% notional" independently can put 80% of portfolio equity at
risk while both believe they are within their limits.

Every order from every strategy therefore passes through ``reserve()`` before
execution. ``reserve()`` sums the committed exposure of **all** registered
strategies, adds the requested notional, and compares the projected total
against the global limit:

    Σ exposure(strategy_i) + requested <= max_total_exposure_pct × equity

Atomicity
---------
The check and the commit happen in one critical section under a single
``threading.RLock``. That is what makes two strategies racing toward the last
slice of the limit safe: whichever acquires the lock first commits, and the
second sees the first's exposure already counted and is denied. There are no
``await`` points inside the critical section, so the same guarantee holds for
strategies running as concurrent asyncio tasks on one event loop and for
strategies running on separate threads.

A rejected reservation is never partially applied — ``_committed`` is mutated
only after every limit check passes.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable

import pandas as pd

logger = logging.getLogger(__name__)


class RiskDecisionType(str, Enum):
    ALLOW = "ALLOW"
    REJECT = "REJECT"


class RiskRejectionCode(str, Enum):
    """Why a reservation was refused — surfaced in alerts and metrics."""

    UNREGISTERED_STRATEGY = "UNREGISTERED_STRATEGY"
    STRATEGY_KILLED = "STRATEGY_KILLED"
    PORTFOLIO_HALTED = "PORTFOLIO_HALTED"
    GLOBAL_EXPOSURE_EXCEEDED = "GLOBAL_EXPOSURE_EXCEEDED"
    STRATEGY_ALLOCATION_EXCEEDED = "STRATEGY_ALLOCATION_EXCEEDED"
    INVALID_REQUEST = "INVALID_REQUEST"
    NO_EQUITY = "NO_EQUITY"


class PortfolioRiskError(RuntimeError):
    """Raised for programming errors (unknown strategy, bad configuration)."""


@dataclass(frozen=True)
class PortfolioRiskConfig:
    """Global portfolio limits.

    ``max_total_exposure_pct`` is a fraction of total portfolio equity and is
    the hard ceiling the aggregate check enforces. ``max_strategy_utilization``
    bounds how much of its own allocation a single strategy may use, so one
    strategy cannot consume the entire portfolio limit while others are flat.
    """

    max_total_exposure_pct: float = 1.0
    max_strategy_utilization: float = 1.0
    enforce_allocation_cap: bool = True
    #: Absolute tolerance for float comparison at the limit boundary.
    epsilon: float = 1e-9

    def __post_init__(self) -> None:
        if not 0.0 < self.max_total_exposure_pct <= 10.0:
            raise PortfolioRiskError(
                f"max_total_exposure_pct must be in (0, 10], "
                f"got {self.max_total_exposure_pct}"
            )
        if not 0.0 < self.max_strategy_utilization <= 10.0:
            raise PortfolioRiskError(
                f"max_strategy_utilization must be in (0, 10], "
                f"got {self.max_strategy_utilization}"
            )
        if self.epsilon < 0:
            raise PortfolioRiskError(f"epsilon must be >= 0, got {self.epsilon}")


@dataclass(frozen=True)
class StrategyAllocation:
    """One strategy's share of portfolio equity."""

    strategy_id: str
    allocation_pct: float
    architecture: str = ""
    symbol: str = ""
    timeframe: str = ""

    def __post_init__(self) -> None:
        if not 0.0 < self.allocation_pct <= 1.0:
            raise PortfolioRiskError(
                f"{self.strategy_id}: allocation_pct must be in (0, 1], "
                f"got {self.allocation_pct}"
            )


@dataclass(frozen=True)
class ExposureDecision:
    """Outcome of one ``reserve()`` call."""

    decision: RiskDecisionType
    strategy_id: str
    requested_notional: float
    projected_total: float
    limit: float
    equity: float
    reason: str = ""
    code: RiskRejectionCode | None = None
    per_strategy_exposure: dict[str, float] = field(default_factory=dict)
    timestamp: pd.Timestamp | None = None

    @property
    def allowed(self) -> bool:
        return self.decision is RiskDecisionType.ALLOW

    @property
    def utilization_pct(self) -> float:
        """Projected total as a fraction of the global limit."""
        return (self.projected_total / self.limit) if self.limit > 0 else 0.0

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["decision"] = self.decision.value
        payload["code"] = self.code.value if self.code else None
        payload["timestamp"] = str(self.timestamp) if self.timestamp else None
        payload["utilization_pct"] = self.utilization_pct
        return payload


class PortfolioRiskManager:
    """Aggregate-exposure gate shared by every strategy in the portfolio.

    Distinct from ``engine.risk.RiskManager``, which evaluates a *single*
    strategy's drawdown, breakers, and reconciliation. This class answers only
    one question — "does the portfolio have room for this order?" — and answers
    it atomically.

    Wiring::

        risk = PortfolioRiskManager(equity_provider=lambda: total_equity)
        risk.register(StrategyAllocation("Architecture-D-ETH", 0.60))
        risk.register(StrategyAllocation("Architecture-C-ETH", 0.40))

        decision = risk.reserve("Architecture-D-ETH", notional=1500.0)
        if not decision.allowed:
            ...            # no order is placed
    """

    def __init__(
        self,
        *,
        config: PortfolioRiskConfig | None = None,
        equity_provider: Callable[[], float] | None = None,
        initial_equity: float = 0.0,
        now_fn: Callable[[], pd.Timestamp] | None = None,
        on_reject: Callable[[ExposureDecision], None] | None = None,
    ) -> None:
        self.config = config or PortfolioRiskConfig()
        self._equity_provider = equity_provider
        self._equity = float(initial_equity)
        self._now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))
        self._on_reject = on_reject
        self._lock = threading.RLock()
        self._allocations: dict[str, StrategyAllocation] = {}
        self._committed: dict[str, float] = {}
        self._killed: dict[str, str] = {}
        self._halted: bool = False
        self._halt_reason: str = ""
        self._rejections: int = 0
        self._approvals: int = 0

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, allocation: StrategyAllocation) -> None:
        """Register a strategy and its allocation. Idempotent per strategy_id."""
        with self._lock:
            self._allocations[allocation.strategy_id] = allocation
            self._committed.setdefault(allocation.strategy_id, 0.0)

    def register_many(self, allocations: list[StrategyAllocation]) -> None:
        with self._lock:
            for allocation in allocations:
                self.register(allocation)

    def set_reject_callback(
        self, callback: Callable[[ExposureDecision], None] | None
    ) -> None:
        """Install the hook invoked on every denial (alerting, metrics)."""
        self._on_reject = callback

    def unregister(self, strategy_id: str) -> None:
        with self._lock:
            self._allocations.pop(strategy_id, None)
            self._committed.pop(strategy_id, None)
            self._killed.pop(strategy_id, None)

    def total_allocation_pct(self) -> float:
        with self._lock:
            return sum(a.allocation_pct for a in self._allocations.values())

    def validate_allocations(self, *, tolerance: float = 1e-6) -> None:
        """Raise if allocations oversubscribe the portfolio.

        Under-allocation is legal (deliberately holding cash); over-allocation
        is a configuration error, because every strategy would be sized against
        equity the portfolio does not have.
        """
        with self._lock:
            total = sum(a.allocation_pct for a in self._allocations.values())
            if total > 1.0 + tolerance:
                detail = ", ".join(
                    f"{a.strategy_id}={a.allocation_pct:.4f}"
                    for a in sorted(
                        self._allocations.values(), key=lambda x: x.strategy_id
                    )
                )
                raise PortfolioRiskError(
                    f"strategy allocations sum to {total:.4f} > 1.0 "
                    f"({detail}); portfolio equity would be oversubscribed"
                )

    # ------------------------------------------------------------------
    # Equity
    # ------------------------------------------------------------------

    def set_equity(self, equity: float) -> None:
        with self._lock:
            self._equity = float(equity)

    def equity(self) -> float:
        """Total portfolio equity (provider wins when supplied)."""
        if self._equity_provider is not None:
            return float(self._equity_provider())
        with self._lock:
            return self._equity

    def global_limit(self) -> float:
        return self.equity() * self.config.max_total_exposure_pct

    def strategy_limit(self, strategy_id: str) -> float:
        with self._lock:
            allocation = self._allocations.get(strategy_id)
        if allocation is None:
            raise PortfolioRiskError(f"unknown strategy_id {strategy_id!r}")
        return (
            self.equity()
            * allocation.allocation_pct
            * self.config.max_strategy_utilization
        )

    # ------------------------------------------------------------------
    # Exposure accounting
    # ------------------------------------------------------------------

    def exposure_of(self, strategy_id: str) -> float:
        with self._lock:
            return self._committed.get(strategy_id, 0.0)

    def total_exposure(self) -> float:
        """Aggregate exposure across **all** registered strategies."""
        with self._lock:
            return sum(self._committed.values())

    def per_strategy_exposure(self) -> dict[str, float]:
        with self._lock:
            return dict(self._committed)

    # ------------------------------------------------------------------
    # The gate
    # ------------------------------------------------------------------

    def reserve(
        self,
        strategy_id: str,
        notional: float,
        *,
        reason: str = "",
    ) -> ExposureDecision:
        """Atomically check the aggregate limit and commit on approval.

        Returns an ``ExposureDecision``; callers must place no order unless
        ``decision.allowed``. On rejection nothing is committed.
        """
        requested = float(notional)
        with self._lock:
            now = pd.Timestamp(self._now_fn())
            equity = self.equity()
            limit = equity * self.config.max_total_exposure_pct
            current_total = sum(self._committed.values())
            projected = current_total + requested

            def _reject(code: RiskRejectionCode, message: str) -> ExposureDecision:
                self._rejections += 1
                return ExposureDecision(
                    decision=RiskDecisionType.REJECT,
                    strategy_id=strategy_id,
                    requested_notional=requested,
                    projected_total=projected,
                    limit=limit,
                    equity=equity,
                    reason=message,
                    code=code,
                    per_strategy_exposure=dict(self._committed),
                    timestamp=now,
                )

            if strategy_id not in self._allocations:
                decision = _reject(
                    RiskRejectionCode.UNREGISTERED_STRATEGY,
                    f"strategy {strategy_id!r} is not registered with the "
                    f"portfolio risk manager",
                )
            elif self._halted:
                decision = _reject(
                    RiskRejectionCode.PORTFOLIO_HALTED,
                    f"portfolio halted: {self._halt_reason}",
                )
            elif strategy_id in self._killed:
                decision = _reject(
                    RiskRejectionCode.STRATEGY_KILLED,
                    f"strategy kill switch engaged: {self._killed[strategy_id]}",
                )
            elif not (requested > 0.0):
                decision = _reject(
                    RiskRejectionCode.INVALID_REQUEST,
                    f"requested notional must be > 0, got {requested}",
                )
            elif not (equity > 0.0):
                decision = _reject(
                    RiskRejectionCode.NO_EQUITY,
                    f"portfolio equity is {equity}; cannot size any exposure",
                )
            elif projected > limit + self.config.epsilon:
                decision = _reject(
                    RiskRejectionCode.GLOBAL_EXPOSURE_EXCEEDED,
                    f"projected total exposure {projected:.4f} would exceed the "
                    f"global limit {limit:.4f} "
                    f"({self.config.max_total_exposure_pct:.2%} of equity "
                    f"{equity:.4f}); current aggregate {current_total:.4f} "
                    f"across {len(self._committed)} strategies",
                )
            else:
                strategy_projected = self._committed.get(strategy_id, 0.0) + requested
                allocation = self._allocations[strategy_id]
                strategy_cap = (
                    equity
                    * allocation.allocation_pct
                    * self.config.max_strategy_utilization
                )
                if (
                    self.config.enforce_allocation_cap
                    and strategy_projected > strategy_cap + self.config.epsilon
                ):
                    decision = _reject(
                        RiskRejectionCode.STRATEGY_ALLOCATION_EXCEEDED,
                        f"projected strategy exposure {strategy_projected:.4f} "
                        f"would exceed its allocation cap {strategy_cap:.4f} "
                        f"({allocation.allocation_pct:.2%} of equity "
                        f"{equity:.4f})",
                    )
                else:
                    # Commit inside the same critical section as the check.
                    self._committed[strategy_id] = strategy_projected
                    self._approvals += 1
                    decision = ExposureDecision(
                        decision=RiskDecisionType.ALLOW,
                        strategy_id=strategy_id,
                        requested_notional=requested,
                        projected_total=projected,
                        limit=limit,
                        equity=equity,
                        reason=reason or "within portfolio limits",
                        per_strategy_exposure=dict(self._committed),
                        timestamp=now,
                    )

        if not decision.allowed:
            logger.warning(
                "portfolio risk REJECT strategy=%s code=%s requested=%.4f "
                "projected=%.4f limit=%.4f — %s",
                decision.strategy_id,
                decision.code.value if decision.code else "?",
                decision.requested_notional,
                decision.projected_total,
                decision.limit,
                decision.reason,
            )
            if self._on_reject is not None:
                try:
                    self._on_reject(decision)
                except Exception:  # noqa: BLE001 — alerting must not block risk
                    logger.exception("portfolio risk reject callback failed")
        else:
            logger.info(
                "portfolio risk ALLOW strategy=%s notional=%.4f "
                "total=%.4f/%.4f (%.1f%% of limit)",
                decision.strategy_id,
                decision.requested_notional,
                decision.projected_total,
                decision.limit,
                decision.utilization_pct * 100.0,
            )
        return decision

    def release(self, strategy_id: str, notional: float | None = None) -> float:
        """Free exposure after an exit. ``None`` releases the whole position.

        Returns the strategy's remaining committed exposure. Clamped at zero so
        a double-release cannot manufacture negative exposure and thereby free
        room in the global limit.
        """
        with self._lock:
            if strategy_id not in self._committed:
                raise PortfolioRiskError(f"unknown strategy_id {strategy_id!r}")
            if notional is None:
                self._committed[strategy_id] = 0.0
            else:
                remaining = self._committed[strategy_id] - float(notional)
                self._committed[strategy_id] = max(0.0, remaining)
            return self._committed[strategy_id]

    def set_exposure(self, strategy_id: str, notional: float) -> None:
        """Reconcile committed exposure to an observed value (post-fill truth)."""
        with self._lock:
            if strategy_id not in self._committed:
                raise PortfolioRiskError(f"unknown strategy_id {strategy_id!r}")
            self._committed[strategy_id] = max(0.0, float(notional))

    # ------------------------------------------------------------------
    # Kill switches
    # ------------------------------------------------------------------

    def kill_strategy(self, strategy_id: str, reason: str) -> None:
        """Block new orders from one strategy only.

        Other strategies keep trading — this is the independence requirement.
        """
        with self._lock:
            if strategy_id not in self._allocations:
                raise PortfolioRiskError(f"unknown strategy_id {strategy_id!r}")
            self._killed.setdefault(strategy_id, reason)

    def revive_strategy(self, strategy_id: str) -> None:
        with self._lock:
            self._killed.pop(strategy_id, None)

    def is_strategy_killed(self, strategy_id: str) -> bool:
        with self._lock:
            return strategy_id in self._killed

    def halt_portfolio(self, reason: str) -> list[str]:
        """Portfolio-wide emergency stop; returns the strategies affected.

        This is the *only* path by which one strategy's problem may stop
        another, and it is an explicit central decision rather than a side
        effect.
        """
        with self._lock:
            self._halted = True
            self._halt_reason = reason
            affected = sorted(self._allocations)
            for strategy_id in affected:
                self._killed.setdefault(strategy_id, f"portfolio halt: {reason}")
            return affected

    def resume_portfolio(self) -> None:
        with self._lock:
            self._halted = False
            self._halt_reason = ""
            self._killed.clear()

    @property
    def halted(self) -> bool:
        with self._lock:
            return self._halted

    @property
    def halt_reason(self) -> str:
        with self._lock:
            return self._halt_reason

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        equity = self.equity()
        with self._lock:
            limit = equity * self.config.max_total_exposure_pct
            total = sum(self._committed.values())
            return {
                "equity": equity,
                "global_limit": limit,
                "total_exposure": total,
                "headroom": limit - total,
                "utilization_pct": (total / limit) if limit > 0 else 0.0,
                "halted": self._halted,
                "halt_reason": self._halt_reason,
                "approvals": self._approvals,
                "rejections": self._rejections,
                "strategies": {
                    sid: {
                        "allocation_pct": alloc.allocation_pct,
                        "architecture": alloc.architecture,
                        "symbol": alloc.symbol,
                        "timeframe": alloc.timeframe,
                        "exposure": self._committed.get(sid, 0.0),
                        "limit": (
                            equity
                            * alloc.allocation_pct
                            * self.config.max_strategy_utilization
                        ),
                        "killed": sid in self._killed,
                        "kill_reason": self._killed.get(sid, ""),
                    }
                    for sid, alloc in sorted(self._allocations.items())
                },
            }


def allocations_from_settings(settings_list: list[Any]) -> list[StrategyAllocation]:
    """Build allocations from ``StrategySettings`` objects."""
    return [
        StrategyAllocation(
            strategy_id=s.strategy_id,
            allocation_pct=float(s.risk.allocation_pct),
            architecture=s.architecture,
            symbol=s.symbol,
            timeframe=s.timeframe,
        )
        for s in settings_list
    ]


#: The portfolio-level manager is *the* central RiskManager for orchestration.
#: Exposed under both names: the descriptive one, and the role name used in the
#: architecture docs. ``engine.risk.RiskManager`` remains the per-strategy
#: drawdown/breaker facade and is unchanged.
RiskManager = PortfolioRiskManager

__all__ = [
    "ExposureDecision",
    "PortfolioRiskConfig",
    "PortfolioRiskError",
    "PortfolioRiskManager",
    "RiskDecisionType",
    "RiskManager",
    "RiskRejectionCode",
    "StrategyAllocation",
    "allocations_from_settings",
]
