"""Risk management & circuit breaker layer for paper/live execution."""

from __future__ import annotations

from engine.risk.breakers import CircuitBreaker
from engine.risk.config import RiskConfig
from engine.risk.engine import RiskAction, RiskEngine, RiskVerdict, is_entry_signal
from engine.risk.manager import (
    RiskDecision,
    RiskManager,
    default_risk_state_path,
    format_risk_alert,
    make_flat_signal,
)
from engine.risk.reconcile import Discrepancy, PaperReconciler, StateReconciler
from engine.risk.state import RiskState, RiskStateStore, RiskStatus

__all__ = [
    "CircuitBreaker",
    "Discrepancy",
    "PaperReconciler",
    "RiskAction",
    "RiskConfig",
    "RiskDecision",
    "RiskEngine",
    "RiskManager",
    "RiskState",
    "RiskStateStore",
    "RiskStatus",
    "RiskVerdict",
    "StateReconciler",
    "default_risk_state_path",
    "format_risk_alert",
    "is_entry_signal",
    "make_flat_signal",
]
