"""Async Telegram notification layer for Position Manager FSM events.

Isolated from the synchronous ``engine.runner.notifier.TelegramNotifier`` used
by the paper runner. This module is intended for fire-and-forget alerts from
the async trading loop without blocking ``PositionStateMachine`` transitions.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any

import aiohttp

from engine.proxy import make_proxied_session

logger = logging.getLogger(__name__)

_TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"


class TransitionNotifier(ABC):
    """Optional subscriber interface for ``PositionStateMachine`` transitions.

    Wire into the manager after a successful ``fsm.transition(...)``::

        old = position.state
        fsm.transition(position, new_state, reason=reason)
        notifier.on_fsm_transition(position, old, position.state, reason)

    Implementations must never raise into the FSM — fail soft and log.
    """

    @abstractmethod
    def on_fsm_transition(
        self,
        position: Any,
        from_state: Any,
        to_state: Any,
        reason: str = "",
    ) -> None:
        """React to a completed state transition (fire-and-forget)."""


class TelegramNotifier(TransitionNotifier):
    """Non-blocking Telegram Bot API client for real-time trade alerts.

    Uses ``aiohttp`` for async POSTs. ``send_message`` schedules work on the
    running event loop and returns immediately so the trading FSM is never
    blocked by network I/O.
    """

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        *,
        timeout_sec: float = 5.0,
        parse_mode: str = "Markdown",
    ) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.timeout_sec = timeout_sec
        self.parse_mode = parse_mode
        self._session: aiohttp.ClientSession | None = None
        self._pending: set[asyncio.Task[None]] = set()

    # ------------------------------------------------------------------
    # Fire-and-forget send
    # ------------------------------------------------------------------

    def send_message(self, text: str) -> None:
        """Schedule an async Telegram send; never blocks or raises to caller."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning(
                "Telegram send skipped: no running event loop (chat_id=%s)",
                self.chat_id,
            )
            return

        task = loop.create_task(self._post(text), name="telegram-send")
        self._pending.add(task)
        task.add_done_callback(self._on_task_done)

    async def _post(self, text: str) -> None:
        url = _TELEGRAM_API.format(token=self.bot_token)
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": self.parse_mode,
        }
        timeout = aiohttp.ClientTimeout(total=self.timeout_sec)
        request_kwargs: dict[str, Any] = {
            "data": payload,
            "timeout": timeout,
        }

        try:
            session = await self._get_session()
            async with session.post(url, **request_kwargs) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    logger.warning(
                        "Telegram API error status=%s body=%s",
                        resp.status,
                        body[:200],
                    )
        except (asyncio.TimeoutError, aiohttp.ClientError, OSError) as exc:
            logger.warning("Telegram notify failed: %s", exc)
        except Exception as exc:  # noqa: BLE001 — never halt the FSM
            logger.warning("Telegram notify failed unexpectedly: %s", exc)

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            # Same session factory as ccxt (direct or SOCKS5 + optional MITM TLS).
            self._session = make_proxied_session()
        return self._session

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        self._pending.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning("Telegram background task failed: %s", exc)

    async def aclose(self) -> None:
        """Await pending sends and close the HTTP session."""
        if self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)
            self._pending.clear()
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # Formatting helpers (trading events)
    # ------------------------------------------------------------------

    def notify_entry(
        self,
        symbol: str,
        side: str,
        qty: float | str,
        price: float | str,
    ) -> None:
        """Alert on new position entry — 🟢 LONG / 🔴 SHORT."""
        side_u = str(side).upper()
        emoji = "🟢" if side_u in ("LONG", "BUY") else "🔴"
        text = (
            f"{emoji} *{side_u}* — `{symbol}`\n"
            f"Qty: `{qty}`\n"
            f"Price: `{price}`"
        )
        self.send_message(text)

    def notify_partial_tp(
        self,
        symbol: str,
        realized_pnl: float | str,
        remaining_qty: float | str,
    ) -> None:
        """Alert when partial take-profit is secured."""
        text = (
            f"💰 *Partial Profit Secured* — `{symbol}`\n"
            f"Realized PnL: `{realized_pnl}`\n"
            f"Remaining Qty: `{remaining_qty}`"
        )
        self.send_message(text)

    def notify_exit(
        self,
        symbol: str,
        total_pnl: float | str,
        reason: str,
    ) -> None:
        """Alert when a position is fully closed."""
        text = (
            f"🏁 *Position Closed* — `{symbol}`\n"
            f"PnL: `{total_pnl}`\n"
            f"Reason: `{reason}`"
        )
        self.send_message(text)

    def notify_kill_switch(self, symbol: str, reason: str) -> None:
        """Alert when the kill-switch flattens / halts trading."""
        text = (
            f"⚠️ *KILL-SWITCH ACTIVATED* — `{symbol}`\n"
            f"Reason: `{reason}`"
        )
        self.send_message(text)

    # ------------------------------------------------------------------
    # FSM integration hook
    # ------------------------------------------------------------------

    def on_fsm_transition(
        self,
        position: Any,
        from_state: Any,
        to_state: Any,
        reason: str = "",
    ) -> None:
        """Map FSM transitions to formatted alerts (subscribe after ``transition``).

        Suggested wiring in ``PositionManager`` / ``PaperPositionManager``::

            # after: self._fsm.transition(position, new_state, reason=reason)
            # if self._notifier:
            #     self._notifier.on_fsm_transition(
            #         position, previous_state, position.state, reason
            #     )
        """
        symbol = getattr(position, "symbol", "?")
        to_name = getattr(to_state, "value", str(to_state))
        from_name = getattr(from_state, "value", str(from_state))

        # Lightweight lifecycle breadcrumbs; callers should prefer the typed
        # helpers (notify_entry / notify_partial_tp / …) when more context
        # (qty, price, pnl) is available at the call site.
        text = (
            f"🔁 *FSM* — `{symbol}`\n"
            f"`{from_name}` → `{to_name}`\n"
            f"Reason: `{reason or '—'}`"
        )
        self.send_message(text)


__all__ = [
    "TelegramNotifier",
    "TransitionNotifier",
]
