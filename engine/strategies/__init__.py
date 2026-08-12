"""Class-based strategies for the ATR backtester path."""

from engine.strategies.base import BaseStrategy, Signal
from engine.strategies.donchian_atr import DonchianAtrStrategy
from engine.strategies.ema_rsi import EmaRsiStrategy
from engine.strategies.registry import STRATEGIES, create_strategy, strategy_names

__all__ = [
    "BaseStrategy",
    "DonchianAtrStrategy",
    "EmaRsiStrategy",
    "Signal",
    "STRATEGIES",
    "create_strategy",
    "strategy_names",
]
