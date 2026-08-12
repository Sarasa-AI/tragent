"""
Zero-trust reconciliation between internal state and exchange reality.

Compares ``remaining_qty`` to exchange-reported quantity. Divergence beyond
0.1% relative tolerance yields a corrective action or ``ORPHANED`` transition.
Does not call the exchange — snapshots are injected by adapters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from uuid import UUID

from engine.position_manager.models import Position, PositionSide, PositionState
from engine.position_manager.state_machine import PositionStateMachine

logger = logging.getLogger(__name__)

# Relative tolerance: 0.1%
QTY_TOLERANCE = Decimal("0.001")


class ReconciliationOutcome(str, Enum):
    """Result of a reconciliation pass."""

    OK = "OK"
    CORRECTED = "CORRECTED"
    ORPHANED = "ORPHANED"


class CorrectiveActionType(str, Enum):
    """Corrective actions the manager may execute after reconciliation."""

    SYNC_QTY = "SYNC_QTY"
    FLATTEN = "FLATTEN"
    CANCEL_ENTRY = "CANCEL_ENTRY"
    MARK_ORPHANED = "MARK_ORPHANED"
    NONE = "NONE"


@dataclass(frozen=True)
class CorrectiveAction:
    """Instruction describing how to heal (or escalate) a divergence."""

    action_type: CorrectiveActionType
    position_id: UUID
    detail: str
    internal_qty: Decimal | None = None
    exchange_qty: Decimal | None = None
    target_qty: Decimal | None = None


@dataclass(frozen=True)
class ReconciliationResult:
    """Outcome plus optional corrective action."""

    outcome: ReconciliationOutcome
    action: CorrectiveAction | None = None


@dataclass(frozen=True)
class ExchangePositionSnapshot:
    """Minimal exchange view of an open position for one symbol."""

    symbol: str
    side: PositionSide | None
    qty: Decimal
    avg_entry_price: Decimal | None = None
    fetched_at: datetime | None = None


@dataclass(frozen=True)
class ExchangeOrderSnapshot:
    """Minimal exchange view of a single order."""

    exchange_order_id: str
    status: str  # e.g. "NEW", "PARTIALLY_FILLED", "FILLED", "CANCELED", "REJECTED"
    filled_qty: Decimal
    avg_fill_price: Decimal | None = None
    remaining_qty: Decimal | None = None
    fetched_at: datetime | None = None


class ReconciliationEngine:
    """
    Compare internal Position fields against exchange snapshots.

    Tolerance rule: divergence is material when
    ``abs(internal - exchange) / max(internal, exchange, eps) > 0.001``.
    """

    def __init__(self, state_machine: PositionStateMachine | None = None) -> None:
        self._fsm = state_machine or PositionStateMachine()

    # ------------------------------------------------------------------
    # Entry order
    # ------------------------------------------------------------------

    def reconcile_entry_order(
        self,
        position: Position,
        order: ExchangeOrderSnapshot,
        *,
        expected_qty: Decimal | None = None,
    ) -> ReconciliationResult:
        """
        Reconcile a pending entry order against the exchange order snapshot.

        - ``FILLED`` with matching qty → OK (caller transitions to OPEN).
        - ``REJECTED`` / canceled with no fill → CORRECTED (cancel entry).
        - Material fill/qty divergence → ORPHANED.
        """
        if PositionState(position.state) is not PositionState.PENDING_ENTRY:
            return ReconciliationResult(outcome=ReconciliationOutcome.OK)

        status = order.status.upper()
        expected = expected_qty if expected_qty is not None else position.qty

        if status in {"REJECTED", "CANCELED", "CANCELLED", "EXPIRED"}:
            if order.filled_qty > 0:
                return self._orphan(
                    position,
                    f"entry {status} with unexpected fill qty={order.filled_qty}",
                    internal_qty=expected,
                    exchange_qty=order.filled_qty,
                )
            action = CorrectiveAction(
                action_type=CorrectiveActionType.CANCEL_ENTRY,
                position_id=position.position_id,
                detail=f"entry order {status}",
                internal_qty=expected,
                exchange_qty=Decimal("0"),
                target_qty=Decimal("0"),
            )
            return ReconciliationResult(
                outcome=ReconciliationOutcome.CORRECTED,
                action=action,
            )

        if status == "FILLED":
            if self._is_divergent(expected, order.filled_qty):
                return self._orphan(
                    position,
                    f"entry fill qty divergence: internal={expected} "
                    f"exchange={order.filled_qty}",
                    internal_qty=expected,
                    exchange_qty=order.filled_qty,
                )
            return ReconciliationResult(outcome=ReconciliationOutcome.OK)

        if status == "PARTIALLY_FILLED":
            # Partial entry fill beyond tolerance of expected → orphan for review
            if self._is_divergent(expected, order.filled_qty):
                # Partial fills are expected to diverge from full expected qty;
                # only orphan if filled exceeds expected (overfill).
                if order.filled_qty > expected * (Decimal("1") + QTY_TOLERANCE):
                    return self._orphan(
                        position,
                        f"entry overfill: filled={order.filled_qty} expected={expected}",
                        internal_qty=expected,
                        exchange_qty=order.filled_qty,
                    )
            return ReconciliationResult(outcome=ReconciliationOutcome.OK)

        return ReconciliationResult(outcome=ReconciliationOutcome.OK)

    # ------------------------------------------------------------------
    # Open position
    # ------------------------------------------------------------------

    def reconcile_open_position(
        self,
        position: Position,
        snapshot: ExchangePositionSnapshot,
    ) -> ReconciliationResult:
        """
        Compare ``position.remaining_qty`` to exchange-reported qty.

        Within 0.1% → OK.
        Divergent → CORRECTED (``SYNC_QTY``) when exchange still holds a
        position; ORPHANED when the exchange reports zero / missing side
        while we believe size remains, or when side disagrees.
        """
        state = PositionState(position.state)
        if state not in (PositionState.OPEN, PositionState.PARTIALLY_CLOSED):
            return ReconciliationResult(outcome=ReconciliationOutcome.OK)

        internal = position.remaining_qty
        exchange_qty = snapshot.qty

        # Side mismatch with open size → orphan
        if (
            snapshot.side is not None
            and PositionSide(position.side) is not snapshot.side
            and exchange_qty > 0
        ):
            return self._orphan(
                position,
                f"side mismatch: internal={position.side.value} "
                f"exchange={snapshot.side.value}",
                internal_qty=internal,
                exchange_qty=exchange_qty,
            )

        # Exchange flat while we hold size → orphan (external close / ghost)
        if exchange_qty == 0 and internal > 0:
            return self._orphan(
                position,
                f"exchange flat but internal remaining_qty={internal}",
                internal_qty=internal,
                exchange_qty=exchange_qty,
            )

        if not self._is_divergent(internal, exchange_qty):
            return ReconciliationResult(outcome=ReconciliationOutcome.OK)

        # Material divergence with exchange still open → sync to exchange truth
        logger.warning(
            "[%s] Qty divergence: internal=%s exchange=%s — syncing",
            position.position_id,
            internal,
            exchange_qty,
        )
        action = CorrectiveAction(
            action_type=CorrectiveActionType.SYNC_QTY,
            position_id=position.position_id,
            detail=(
                f"remaining_qty {internal} → {exchange_qty} "
                f"(>{QTY_TOLERANCE} relative tolerance)"
            ),
            internal_qty=internal,
            exchange_qty=exchange_qty,
            target_qty=exchange_qty,
        )
        return ReconciliationResult(
            outcome=ReconciliationOutcome.CORRECTED,
            action=action,
        )

    # ------------------------------------------------------------------
    # Exit order
    # ------------------------------------------------------------------

    def reconcile_exit_order(
        self,
        position: Position,
        order: ExchangeOrderSnapshot,
        *,
        expected_exit_qty: Decimal,
    ) -> ReconciliationResult:
        """
        Reconcile an exit order fill against expected exit quantity.

        Rejected exits with remaining size → ORPHANED (may still be open).
        Filled qty divergent beyond 0.1% → ORPHANED or SYNC corrective action.
        """
        status = order.status.upper()

        if status in {"REJECTED", "CANCELED", "CANCELLED", "EXPIRED"}:
            if position.remaining_qty > 0:
                return self._orphan(
                    position,
                    f"exit order {status} while remaining_qty="
                    f"{position.remaining_qty}",
                    internal_qty=expected_exit_qty,
                    exchange_qty=order.filled_qty,
                )
            return ReconciliationResult(outcome=ReconciliationOutcome.OK)

        if status == "FILLED":
            if self._is_divergent(expected_exit_qty, order.filled_qty):
                # Prefer corrective sync of remaining when under/over-fill is small
                # relative to position but still beyond fill tolerance → orphan
                return self._orphan(
                    position,
                    f"exit fill divergence: expected={expected_exit_qty} "
                    f"filled={order.filled_qty}",
                    internal_qty=expected_exit_qty,
                    exchange_qty=order.filled_qty,
                )
            return ReconciliationResult(outcome=ReconciliationOutcome.OK)

        if status == "PARTIALLY_FILLED":
            # Partial exit fills are informational until complete; overfill orphans
            if order.filled_qty > expected_exit_qty * (Decimal("1") + QTY_TOLERANCE):
                return self._orphan(
                    position,
                    f"exit overfill: filled={order.filled_qty} "
                    f"expected={expected_exit_qty}",
                    internal_qty=expected_exit_qty,
                    exchange_qty=order.filled_qty,
                )
            return ReconciliationResult(outcome=ReconciliationOutcome.OK)

        return ReconciliationResult(outcome=ReconciliationOutcome.OK)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _orphan(
        self,
        position: Position,
        reason: str,
        *,
        internal_qty: Decimal | None,
        exchange_qty: Decimal | None,
    ) -> ReconciliationResult:
        state = PositionState(position.state)
        if state is not PositionState.ORPHANED and state is not PositionState.CLOSED:
            # Only transition when the edge is legal; otherwise still report orphan
            if self._fsm.can_transition(position, PositionState.ORPHANED):
                self._fsm.transition(
                    position,
                    PositionState.ORPHANED,
                    reason=reason,
                )
            else:
                position.orphan_reason = reason

        action = CorrectiveAction(
            action_type=CorrectiveActionType.MARK_ORPHANED,
            position_id=position.position_id,
            detail=reason,
            internal_qty=internal_qty,
            exchange_qty=exchange_qty,
        )
        logger.error("[%s] ORPHANED: %s", position.position_id, reason)
        return ReconciliationResult(
            outcome=ReconciliationOutcome.ORPHANED,
            action=action,
        )

    @staticmethod
    def _is_divergent(internal: Decimal, exchange: Decimal) -> bool:
        """True when relative |diff| exceeds 0.1% of the larger absolute qty."""
        diff = abs(internal - exchange)
        baseline = max(abs(internal), abs(exchange), Decimal("1E-12"))
        return (diff / baseline) > QTY_TOLERANCE
