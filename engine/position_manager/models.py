"""
Core data models for the Position Manager.

All monetary and size fields use ``decimal.Decimal`` — never float.
State mutations must go through ``PositionStateMachine.transition``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Annotated
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class PositionSide(str, Enum):
    """Direction of the open position."""

    LONG = "LONG"
    SHORT = "SHORT"


class PositionState(str, Enum):
    """Explicit lifecycle states. ``CLOSED`` is the only terminal state."""

    PENDING_ENTRY = "PENDING_ENTRY"
    OPEN = "OPEN"
    PARTIALLY_CLOSED = "PARTIALLY_CLOSED"
    CLOSED = "CLOSED"
    ORPHANED = "ORPHANED"


class ExitReason(str, Enum):
    """Why an exit order was generated."""

    PARTIAL_TP = "PARTIAL_TP"
    TRAILING_STOP = "TRAILING_STOP"
    KILL_SWITCH = "KILL_SWITCH"
    RECONCILIATION = "RECONCILIATION"
    MANUAL = "MANUAL"


class OrderIntent(str, Enum):
    """High-level intent for orders emitted by the manager."""

    ENTRY = "ENTRY"
    PARTIAL_EXIT = "PARTIAL_EXIT"
    FULL_EXIT = "FULL_EXIT"
    STOP_UPDATE = "STOP_UPDATE"
    FLATTEN = "FLATTEN"


# ---------------------------------------------------------------------------
# Valid state transition table
# ---------------------------------------------------------------------------

VALID_TRANSITIONS: dict[PositionState, list[PositionState]] = {
    PositionState.PENDING_ENTRY: [
        PositionState.OPEN,
        PositionState.CLOSED,
        PositionState.ORPHANED,
    ],
    PositionState.OPEN: [
        PositionState.PARTIALLY_CLOSED,
        PositionState.CLOSED,
        PositionState.ORPHANED,
    ],
    PositionState.PARTIALLY_CLOSED: [
        PositionState.CLOSED,
        PositionState.ORPHANED,
    ],
    PositionState.ORPHANED: [
        PositionState.OPEN,
        PositionState.PARTIALLY_CLOSED,
        PositionState.CLOSED,
    ],
    PositionState.CLOSED: [],  # terminal — no further transitions
}


# ---------------------------------------------------------------------------
# Audit / history entry
# ---------------------------------------------------------------------------


class StateTransitionRecord(BaseModel):
    """Append-only audit entry for a single state change."""

    model_config = ConfigDict(frozen=True)

    from_state: PositionState
    to_state: PositionState
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )
    reason: str = ""


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------

PositiveDecimal = Annotated[Decimal, Field(ge=Decimal("0"))]


class Position(BaseModel):
    """
    Canonical state of one managed position.

    Numeric fields are ``Decimal``.  ``state`` must only be mutated via
    ``PositionStateMachine.transition``.
    """

    model_config = ConfigDict(validate_assignment=True)

    position_id: UUID = Field(default_factory=uuid4)
    symbol: str
    side: PositionSide

    entry_price: PositiveDecimal = Decimal("0")
    current_stop_price: PositiveDecimal | None = None
    qty: PositiveDecimal = Decimal("0")
    remaining_qty: PositiveDecimal = Decimal("0")

    state: PositionState = PositionState.PENDING_ENTRY
    partial_tp_fired: bool = False

    # Optional exit levels (set at entry / by orchestrator)
    partial_tp_price: PositiveDecimal | None = None
    initial_stop_price: PositiveDecimal | None = None

    # Append-only audit log (state machine owns writes)
    state_history: list[StateTransitionRecord] = Field(default_factory=list)

    orphan_reason: str = ""
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )
    opened_at: datetime | None = None
    closed_at: datetime | None = None

    @field_validator(
        "entry_price",
        "current_stop_price",
        "qty",
        "remaining_qty",
        "partial_tp_price",
        "initial_stop_price",
        mode="before",
    )
    @classmethod
    def _coerce_decimal(cls, value: object) -> object:
        if value is None:
            return value
        if isinstance(value, Decimal):
            return value
        if isinstance(value, (int, str)):
            return Decimal(str(value))
        if isinstance(value, float):
            raise TypeError(
                "float is forbidden for financial fields; use Decimal or str"
            )
        return value

    @property
    def is_terminal(self) -> bool:
        """True when the position can no longer transition."""
        return self.state is PositionState.CLOSED
