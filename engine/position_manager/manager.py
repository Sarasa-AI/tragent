"""
Abstract Position Manager composing the four architectural pillars.

Pillars:
  1. ``PositionStateMachine``  — deterministic lifecycle
  2. ``RiskEngine``            — Decimal sizing / fill-anchored stops
  3. ``ExitOrchestrator``      — stateless partial TP + chandelier
  4. ``ReconciliationEngine``  — zero-trust qty verification

Exchange I/O is deferred to subclasses via the abstract adapter methods.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Any
from uuid import UUID

from engine.position_manager.exit_orchestrator import (
    ExitInstruction,
    ExitOrchestrator,
)
from engine.position_manager.models import (
    ExitReason,
    OrderIntent,
    Position,
    PositionSide,
    PositionState,
)
from engine.position_manager.reconciliation import (
    CorrectiveAction,
    CorrectiveActionType,
    ExchangeOrderSnapshot,
    ExchangePositionSnapshot,
    ReconciliationEngine,
    ReconciliationOutcome,
    ReconciliationResult,
)
from engine.position_manager.risk_engine import RiskEngine, SizingResult
from engine.position_manager.state_machine import PositionStateMachine

logger = logging.getLogger(__name__)


class PositionManager(ABC):
    """
    Single entry-point for position lifecycle actions.

    Subclass and implement the four exchange-adapter hooks. Strategy code
    must never call the exchange directly — always go through this interface.
    """

    def __init__(
        self,
        *,
        risk_engine: RiskEngine | None = None,
        exit_orchestrator: ExitOrchestrator | None = None,
        state_machine: PositionStateMachine | None = None,
        reconciliation: ReconciliationEngine | None = None,
    ) -> None:
        self._fsm = state_machine or PositionStateMachine()
        self._risk = risk_engine or RiskEngine()
        self._orch = exit_orchestrator or ExitOrchestrator()
        self._recon = reconciliation or ReconciliationEngine(self._fsm)
        self._positions: dict[UUID, Position] = {}

    # ==================================================================
    # Abstract exchange-adapter interface
    # ==================================================================

    @abstractmethod
    def _submit_entry_order(
        self,
        position: Position,
        qty: Decimal,
        estimated_price: Decimal,
    ) -> dict[str, Any]:
        """
        Submit the entry order to the exchange.

        Return an adapter-defined order acknowledgement dict
        (must include at least an exchange / client order id).
        Do not block until filled — reconciliation confirms fills.
        """

    @abstractmethod
    def _submit_exit_order(
        self,
        position: Position,
        instruction: ExitInstruction,
    ) -> dict[str, Any]:
        """
        Submit an exit / flatten / stop-update order.

        Return an adapter-defined order acknowledgement dict.
        """

    @abstractmethod
    def _cancel_order(self, position: Position, order_id: str) -> bool:
        """Cancel an open order. Return True if cancellation was accepted."""

    @abstractmethod
    def _fetch_position_snapshot(self, symbol: str) -> ExchangePositionSnapshot:
        """Fetch the exchange's current open-position snapshot for ``symbol``."""

    # ==================================================================
    # Kill switch
    # ==================================================================

    def engage_kill_switch(self, position_id: UUID) -> list[ExitInstruction]:
        """
        Emergency flatten.

        Immediately transitions the position to ``ORPHANED`` (when legal)
        and returns MARKET ``reduce_only=True`` instructions for the full
        ``remaining_qty``. Adapter subclasses dispatch via ``_submit_exit_order``.
        """
        position = self._require_position(position_id)

        if position.is_terminal:
            logger.warning(
                "[%s] Kill switch on CLOSED position — no-op",
                position_id,
            )
            return []

        reason = "kill switch engaged"
        if self._fsm.can_transition(position, PositionState.ORPHANED):
            self._fsm.transition(
                position,
                PositionState.ORPHANED,
                reason=reason,
            )
        else:
            position.orphan_reason = reason

        remaining = position.remaining_qty
        if remaining <= 0:
            logger.warning(
                "[%s] Kill switch: remaining_qty=0 — no orders",
                position_id,
            )
            return []

        instruction = ExitInstruction(
            reason=ExitReason.KILL_SWITCH,
            intent=OrderIntent.FLATTEN,
            qty=remaining,
            order_type="MARKET",
            reduce_only=True,
        )
        logger.critical(
            "[%s] KILL SWITCH: flattening qty=%s side=%s symbol=%s",
            position_id,
            remaining,
            position.side.value,
            position.symbol,
        )
        return [instruction]

    # ==================================================================
    # Sizing helpers (delegated)
    # ==================================================================

    def size_position(
        self,
        account_equity: Decimal,
        risk_pct: Decimal,
        atr_value: Decimal,
        atr_multiplier: Decimal,
        *,
        entry_price: Decimal | None = None,
        side: PositionSide = PositionSide.LONG,
        confidence_multiplier: Decimal = Decimal("1"),
        min_notional: Decimal | None = None,
    ) -> SizingResult:
        """Delegate to ``RiskEngine.calculate_position_size``."""
        return self._risk.calculate_position_size(
            account_equity,
            risk_pct,
            atr_value,
            atr_multiplier,
            entry_price=entry_price,
            side=side,
            confidence_multiplier=confidence_multiplier,
            min_notional=min_notional,
        )

    # ==================================================================
    # Registry
    # ==================================================================

    def register(self, position: Position) -> Position:
        """Register a position in the in-memory registry."""
        self._positions[position.position_id] = position
        return position

    def get_position(self, position_id: UUID) -> Position | None:
        """Return a registered position, or ``None``."""
        return self._positions.get(position_id)

    def apply_corrective_action(
        self,
        position: Position,
        result: ReconciliationResult,
    ) -> Position:
        """
        Apply a reconciliation corrective action to internal state.

        ``SYNC_QTY`` updates ``remaining_qty`` to exchange truth.
        ``MARK_ORPHANED`` is a no-op here (already applied by recon).
        """
        action: CorrectiveAction | None = result.action
        if action is None:
            return position

        if (
            action.action_type is CorrectiveActionType.SYNC_QTY
            and action.target_qty is not None
        ):
            position.remaining_qty = action.target_qty
            logger.info(
                "[%s] Applied SYNC_QTY → remaining_qty=%s",
                position.position_id,
                action.target_qty,
            )
        return position

    def reconcile_open(
        self,
        position_id: UUID,
    ) -> ReconciliationResult:
        """Fetch exchange snapshot and reconcile an open position."""
        position = self._require_position(position_id)
        snapshot = self._fetch_position_snapshot(position.symbol)
        result = self._recon.reconcile_open_position(position, snapshot)
        if result.outcome is ReconciliationOutcome.CORRECTED:
            self.apply_corrective_action(position, result)
        return result

    def reconcile_entry(
        self,
        position_id: UUID,
        order: ExchangeOrderSnapshot,
        *,
        expected_qty: Decimal | None = None,
    ) -> ReconciliationResult:
        """Reconcile a pending entry order against an exchange order snapshot."""
        position = self._require_position(position_id)
        return self._recon.reconcile_entry_order(
            position,
            order,
            expected_qty=expected_qty,
        )

    def reconcile_exit(
        self,
        position_id: UUID,
        order: ExchangeOrderSnapshot,
        *,
        expected_exit_qty: Decimal,
    ) -> ReconciliationResult:
        """Reconcile an exit order against an exchange order snapshot."""
        position = self._require_position(position_id)
        return self._recon.reconcile_exit_order(
            position,
            order,
            expected_exit_qty=expected_exit_qty,
        )

    # ==================================================================
    # Internals
    # ==================================================================

    def _require_position(self, position_id: UUID) -> Position:
        position = self._positions.get(position_id)
        if position is None:
            raise KeyError(f"Position {position_id} not found in registry")
        return position

    @property
    def state_machine(self) -> PositionStateMachine:
        return self._fsm

    @property
    def risk_engine(self) -> RiskEngine:
        return self._risk

    @property
    def exit_orchestrator(self) -> ExitOrchestrator:
        return self._orch

    @property
    def reconciliation(self) -> ReconciliationEngine:
        return self._recon
