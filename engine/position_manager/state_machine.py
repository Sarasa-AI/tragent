"""
Deterministic FSM for position lifecycle transitions.

This is the **only** module allowed to mutate ``Position.state``.
All other pillars call ``PositionStateMachine.transition``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from engine.position_manager.models import (
    Position,
    PositionState,
    StateTransitionRecord,
    VALID_TRANSITIONS,
)

logger = logging.getLogger(__name__)


class InvalidTransitionError(Exception):
    """Raised when a requested transition is not in ``VALID_TRANSITIONS``."""

    def __init__(
        self,
        position_id: object,
        current: PositionState,
        requested: PositionState,
        allowed: list[PositionState],
    ) -> None:
        self.position_id = position_id
        self.current = current
        self.requested = requested
        self.allowed = allowed
        allowed_vals = [s.value for s in allowed]
        super().__init__(
            f"[{position_id}] Invalid transition {current.value} → "
            f"{requested.value}. Allowed: {allowed_vals}"
        )


class PositionStateMachine:
    """
    Validates and applies state transitions; maintains an append-only audit log.

    Design contract:
    - Every state change goes through ``transition``.
    - ``CLOSED`` is terminal (``VALID_TRANSITIONS[CLOSED] == []``).
    - History is append-only; never rewritten or truncated here.
    """

    def transition(
        self,
        position: Position,
        new_state: PositionState,
        *,
        reason: str = "",
    ) -> Position:
        """
        Move ``position`` to ``new_state`` if permitted by ``VALID_TRANSITIONS``.

        Appends a ``StateTransitionRecord`` to ``position.state_history``.
        Raises ``InvalidTransitionError`` when the edge is not allowed.
        Returns the mutated position (same instance).
        """
        current = PositionState(position.state)
        allowed = VALID_TRANSITIONS.get(current, [])

        if new_state not in allowed:
            raise InvalidTransitionError(
                position.position_id,
                current,
                new_state,
                allowed,
            )

        record = StateTransitionRecord(
            from_state=current,
            to_state=new_state,
            timestamp=datetime.now(timezone.utc),
            reason=reason,
        )
        # Append-only: copy-on-write list to avoid accidental shared mutation
        position.state_history = [*position.state_history, record]
        position.state = new_state

        if new_state is PositionState.ORPHANED and reason:
            position.orphan_reason = reason
        if new_state is PositionState.CLOSED:
            position.closed_at = record.timestamp
        if new_state is PositionState.OPEN and position.opened_at is None:
            position.opened_at = record.timestamp

        logger.info(
            "[%s] %s → %s reason=%r",
            position.position_id,
            current.value,
            new_state.value,
            reason,
        )
        return position

    @staticmethod
    def can_transition(position: Position, new_state: PositionState) -> bool:
        """Return True if ``new_state`` is a legal successor of the current state."""
        current = PositionState(position.state)
        return new_state in VALID_TRANSITIONS.get(current, [])

    @staticmethod
    def assert_state(position: Position, *expected: PositionState) -> None:
        """Raise ``InvalidTransitionError`` if position is not in ``expected``."""
        current = PositionState(position.state)
        if current not in expected:
            raise InvalidTransitionError(
                position.position_id,
                current,
                current,  # requested == current signals assertion failure
                list(expected),
            )
