"""Signal generation layer."""

from engine.signals.primitives import (
    PRIMITIVES,
    compute_signals,
    compute_signals_incremental,
    ma_cross,
    mean_reversion_trigger,
    trend_filter,
    volatility_gate,
)
from engine.signals.types import Direction, Signal
from engine.signals.window import RollingWindow, required_window_size

__all__ = [
    "PRIMITIVES",
    "Direction",
    "RollingWindow",
    "Signal",
    "compute_signals",
    "compute_signals_incremental",
    "ma_cross",
    "mean_reversion_trigger",
    "required_window_size",
    "trend_filter",
    "volatility_gate",
]
