"""Notification layer for paper-trading trade alerts and status reports."""

from __future__ import annotations

import logging
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

from engine.backtest.types import Trade

logger = logging.getLogger(__name__)


def format_trade_message(trade: Trade, symbol: str) -> str:
    """Format a closed-trade alert as Telegram Markdown."""
    side = trade.direction.value.upper()
    emoji = "✅" if trade.net_pnl >= 0 else "❌"
    return (
        f"{emoji} *Trade Closed* — `{symbol}`\n"
        f"Side: `{side}`\n"
        f"Entry: `{trade.entry_price:.4f}` @ `{trade.entry_time}`\n"
        f"Exit: `{trade.exit_price:.4f}` @ `{trade.exit_time}`\n"
        f"Size: `{trade.size:.6f}`\n"
        f"Fee: `{trade.fee:.4f}`\n"
        f"PnL: `{trade.pnl:.4f}`\n"
        f"Net PnL: `{trade.net_pnl:.4f}`\n"
        f"Reason: `{trade.reason}`"
    )


def format_status_message(status_data: dict[str, Any], symbol: str) -> str:
    """Format a status / daily summary report as Telegram Markdown."""
    cash = status_data.get("cash")
    n_trades = status_data.get("n_trades", 0)
    unrealized = status_data.get("unrealized_pnl")
    equity = status_data.get("equity")
    position = status_data.get("position")

    lines = [
        f"📊 *Status Report* — `{symbol}`",
        f"Cash: `{cash}`",
        f"Equity: `{equity}`",
        f"Total Trades: `{n_trades}`",
    ]

    if position is None:
        lines.append("Open Position: `None`")
    else:
        direction = position.get("direction", "?")
        entry = position.get("entry_price")
        size = position.get("size")
        lines.append(
            f"Open Position: `{direction}` @ `{entry}` size=`{size}`"
        )

    if unrealized is None:
        lines.append("Unrealized PnL: `N/A`")
    else:
        lines.append(f"Unrealized PnL: `{unrealized:.4f}`")

    curve = status_data.get("equity_curve") or []
    if curve:
        preview = ", ".join(f"{v:.2f}" for v in curve[-8:])
        lines.append(f"Equity Curve: `{preview}`")
    else:
        lines.append("Equity Curve: `[]`")

    return "\n".join(lines)


class BaseNotifier(ABC):
    """Abstract notifier for trade alerts, status reports, and free-form messages."""

    @abstractmethod
    def notify_trade(self, trade: Trade, symbol: str) -> None:
        """Send a closed-trade alert."""

    @abstractmethod
    def notify_status_report(self, status_data: dict[str, Any], symbol: str) -> None:
        """Send a status / daily summary report."""

    @abstractmethod
    def notify_message(self, message: str) -> None:
        """Send a free-form message."""


class TelegramNotifier(BaseNotifier):
    """Send Markdown alerts to a Telegram chat via Bot API (fail-soft)."""

    def __init__(
        self,
        token: str,
        chat_id: str,
        *,
        timeout_sec: float = 5.0,
    ) -> None:
        self.token = token
        self.chat_id = chat_id
        self.timeout_sec = timeout_sec

    def notify_trade(self, trade: Trade, symbol: str) -> None:
        self._send(format_trade_message(trade, symbol))

    def notify_status_report(self, status_data: dict[str, Any], symbol: str) -> None:
        self._send(format_status_message(status_data, symbol))

    def notify_message(self, message: str) -> None:
        self._send(message)

    def _send(self, text: str) -> None:
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        body = urllib.parse.urlencode(
            {
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": "Markdown",
            }
        ).encode("utf-8")
        request = urllib.request.Request(url, data=body, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                response.read()
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            logger.warning("Telegram notify failed: %s", exc)
        except Exception as exc:  # noqa: BLE001 — never halt the runner
            logger.warning("Telegram notify failed unexpectedly: %s", exc)


class CompositeNotifier(BaseNotifier):
    """Fan-out notifier that forwards to multiple child notifiers."""

    def __init__(self, notifiers: list[BaseNotifier]) -> None:
        self.notifiers = list(notifiers)

    def notify_trade(self, trade: Trade, symbol: str) -> None:
        for notifier in self.notifiers:
            try:
                notifier.notify_trade(trade, symbol)
            except Exception as exc:  # noqa: BLE001
                logger.warning("CompositeNotifier trade fan-out failed: %s", exc)

    def notify_status_report(self, status_data: dict[str, Any], symbol: str) -> None:
        for notifier in self.notifiers:
            try:
                notifier.notify_status_report(status_data, symbol)
            except Exception as exc:  # noqa: BLE001
                logger.warning("CompositeNotifier status fan-out failed: %s", exc)

    def notify_message(self, message: str) -> None:
        for notifier in self.notifiers:
            try:
                notifier.notify_message(message)
            except Exception as exc:  # noqa: BLE001
                logger.warning("CompositeNotifier message fan-out failed: %s", exc)


__all__ = [
    "BaseNotifier",
    "CompositeNotifier",
    "TelegramNotifier",
    "format_status_message",
    "format_trade_message",
]
