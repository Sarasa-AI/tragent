"""Notification transports and per-strategy alert routing.

``TelegramNotifier`` is the transport (one HTTP session, fire-and-forget sends).
``StrategyNotifier`` wraps it with a strategy's identity so no alert can be
emitted anonymously; ``PortfolioNotifier`` is the only channel for genuinely
portfolio-wide messages.
"""

from engine.notifications.strategy_notifier import (
    AlertEvent,
    MessageTransport,
    PortfolioNotifier,
    StrategyAlert,
    StrategyIdentity,
    StrategyNotifier,
    identity_from_settings,
)
from engine.notifications.telegram_notifier import TelegramNotifier, TransitionNotifier

__all__ = [
    "AlertEvent",
    "MessageTransport",
    "PortfolioNotifier",
    "StrategyAlert",
    "StrategyIdentity",
    "StrategyNotifier",
    "TelegramNotifier",
    "TransitionNotifier",
    "identity_from_settings",
]
