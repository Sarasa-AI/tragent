"""Position Manager — deterministic lifecycle, risk, exits, and reconciliation."""

from engine.position_manager.adapters import PaperPositionManager
from engine.position_manager.exit_orchestrator import (
    ExitInstruction,
    ExitOrchestrator,
)
from engine.position_manager.manager import PositionManager
from engine.position_manager.models import (
    ExitReason,
    OrderIntent,
    Position,
    PositionSide,
    PositionState,
    StateTransitionRecord,
    VALID_TRANSITIONS,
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
from engine.position_manager.state_machine import (
    InvalidTransitionError,
    PositionStateMachine,
)

__all__ = [
    "CorrectiveAction",
    "CorrectiveActionType",
    "ExchangeOrderSnapshot",
    "ExchangePositionSnapshot",
    "ExitInstruction",
    "ExitOrchestrator",
    "ExitReason",
    "InvalidTransitionError",
    "OrderIntent",
    "PaperPositionManager",
    "Position",
    "PositionManager",
    "PositionSide",
    "PositionState",
    "PositionStateMachine",
    "ReconciliationEngine",
    "ReconciliationOutcome",
    "ReconciliationResult",
    "RiskEngine",
    "SizingResult",
    "StateTransitionRecord",
    "VALID_TRANSITIONS",
]
