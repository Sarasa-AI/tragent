"""Paper trading runner: feed, broker, notifier, and event loop."""

from __future__ import annotations

from engine.runner.broker import PaperBroker
from engine.runner.feed import CandleFeed, CcxtCandleFeed, MockCandleFeed
from engine.runner.notifier import BaseNotifier, CompositeNotifier, TelegramNotifier
from engine.runner.runner import run_paper_trading

__all__ = [
    "BaseNotifier",
    "CandleFeed",
    "CcxtCandleFeed",
    "CompositeNotifier",
    "MockCandleFeed",
    "PaperBroker",
    "TelegramNotifier",
    "run_paper_trading",
]
