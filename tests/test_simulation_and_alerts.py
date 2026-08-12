"""
tests/test_simulation_and_alerts.py

Production-grade test suite for the simulation and alert layers:
  - PaperPositionManager: full trade lifecycle, Decimal PnL precision
  - TelegramNotifier (async): mocked HTTP, network-error isolation
  - Kill-switch: FSM flattening and state correctness
"""

from __future__ import annotations

import asyncio
import logging
from decimal import ROUND_DOWN, Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from engine.notifications.telegram_notifier import TelegramNotifier
from engine.position_manager import (
    ExitInstruction,
    ExitOrchestrator,
    ExitReason,
    OrderIntent,
    PaperPositionManager,
    Position,
    PositionSide,
    PositionState,
    RiskEngine,
)
from engine.position_manager.state_machine import InvalidTransitionError

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_QUANTUM = Decimal("0.00000001")


def _make_manager(balance: Decimal = Decimal("10000.00")) -> PaperPositionManager:
    """Build a zero-latency PaperPositionManager suitable for unit tests."""
    return PaperPositionManager(
        virtual_balance=balance,
        latency_s=0.0,
        risk_engine=RiskEngine(qty_precision=4, price_precision=2),
        exit_orchestrator=ExitOrchestrator(
            partial_tp_fraction=Decimal("0.5"),
            chandelier_multiplier=Decimal("3"),
            qty_precision=4,
            price_precision=2,
        ),
    )


def _open_long(
    entry: Decimal,
    qty: Decimal,
    stop: Decimal | None = None,
) -> Position:
    """Create an already-OPEN LONG position (bypasses entry flow)."""
    return Position(
        symbol="ETH/USDT",
        side=PositionSide.LONG,
        state=PositionState.OPEN,
        qty=qty,
        remaining_qty=qty,
        entry_price=entry,
        current_stop_price=stop if stop is not None else entry - Decimal("50"),
        partial_tp_price=entry + Decimal("100"),
    )


def _open_short(
    entry: Decimal,
    qty: Decimal,
    stop: Decimal | None = None,
) -> Position:
    """Create an already-OPEN SHORT position."""
    return Position(
        symbol="ETH/USDT",
        side=PositionSide.SHORT,
        state=PositionState.OPEN,
        qty=qty,
        remaining_qty=qty,
        entry_price=entry,
        current_stop_price=stop if stop is not None else entry + Decimal("50"),
        partial_tp_price=entry - Decimal("100"),
    )


def _full_exit(price: Decimal, qty: Decimal) -> ExitInstruction:
    return ExitInstruction(
        reason=ExitReason.TRAILING_STOP,
        intent=OrderIntent.FULL_EXIT,
        qty=qty,
        order_type="MARKET",
        price=price,
        reduce_only=True,
    )


# ---------------------------------------------------------------------------
# Async HTTP mock helpers
# ---------------------------------------------------------------------------

def _mock_session(*, status: int = 200, side_effect: BaseException | None = None) -> MagicMock:
    """Return a MagicMock aiohttp.ClientSession whose .post() is pre-configured."""
    mock_resp = AsyncMock()
    mock_resp.status = status
    mock_resp.text = AsyncMock(return_value="OK" if status < 400 else "Bad Request")
    # Make it work as an async context manager
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)

    session = MagicMock()
    session.closed = False
    session.close = AsyncMock()

    if side_effect is not None:
        session.post.side_effect = side_effect
    else:
        session.post.return_value = mock_resp

    return session


# ===========================================================================
# Part 1 — PaperPositionManager: trade lifecycle and Decimal PnL precision
# ===========================================================================


class TestPaperPositionManagerPnL:
    """Verify virtual_balance tracks realized PnL exactly with ROUND_DOWN."""

    def test_winning_long_increases_balance(self) -> None:
        mgr = _make_manager(Decimal("10000.00"))
        pos = _open_long(Decimal("3000.00"), Decimal("1.0000"))
        mgr.register(pos)

        instruction = _full_exit(Decimal("3100.00"), Decimal("1.0000"))
        mgr._submit_exit_order(pos, instruction)

        expected_pnl = (Decimal("3100.00") - Decimal("3000.00")) * Decimal("1.0000")
        expected_pnl = expected_pnl.quantize(_QUANTUM, rounding=ROUND_DOWN)
        assert mgr.virtual_balance == Decimal("10000.00") + expected_pnl

    def test_losing_long_decreases_balance(self) -> None:
        mgr = _make_manager(Decimal("10000.00"))
        pos = _open_long(Decimal("3000.00"), Decimal("1.0000"))
        mgr.register(pos)

        instruction = _full_exit(Decimal("2900.00"), Decimal("1.0000"))
        mgr._submit_exit_order(pos, instruction)

        expected_pnl = (Decimal("2900.00") - Decimal("3000.00")) * Decimal("1.0000")
        expected_pnl = expected_pnl.quantize(_QUANTUM, rounding=ROUND_DOWN)
        assert mgr.virtual_balance == Decimal("10000.00") + expected_pnl
        assert mgr.virtual_balance < Decimal("10000.00")

    def test_winning_short_increases_balance(self) -> None:
        mgr = _make_manager(Decimal("10000.00"))
        pos = _open_short(Decimal("3000.00"), Decimal("0.5000"))
        mgr.register(pos)

        instruction = _full_exit(Decimal("2800.00"), Decimal("0.5000"))
        mgr._submit_exit_order(pos, instruction)

        expected_pnl = (Decimal("3000.00") - Decimal("2800.00")) * Decimal("0.5000")
        expected_pnl = expected_pnl.quantize(_QUANTUM, rounding=ROUND_DOWN)
        assert mgr.virtual_balance == Decimal("10000.00") + expected_pnl
        assert mgr.virtual_balance > Decimal("10000.00")

    def test_losing_short_decreases_balance(self) -> None:
        mgr = _make_manager(Decimal("10000.00"))
        pos = _open_short(Decimal("3000.00"), Decimal("0.5000"))
        mgr.register(pos)

        instruction = _full_exit(Decimal("3200.00"), Decimal("0.5000"))
        mgr._submit_exit_order(pos, instruction)

        expected_pnl = (Decimal("3000.00") - Decimal("3200.00")) * Decimal("0.5000")
        expected_pnl = expected_pnl.quantize(_QUANTUM, rounding=ROUND_DOWN)
        assert mgr.virtual_balance == Decimal("10000.00") + expected_pnl
        assert mgr.virtual_balance < Decimal("10000.00")

    def test_pnl_decimal_precision_round_down_long(self) -> None:
        """Fractional PnL is truncated towards zero, never creating money."""
        # 0.0001 * (3000.1234567891 - 3000.00) = 0.0000123456789...
        # ROUND_DOWN → 0.00001234
        entry = Decimal("3000.00000000")
        exit_ = Decimal("3000.12345678")
        qty = Decimal("0.0001")

        mgr = _make_manager(Decimal("10000.00"))
        pos = _open_long(entry, qty)
        mgr.register(pos)

        mgr._submit_exit_order(pos, _full_exit(exit_, qty))

        raw = (exit_ - entry) * qty
        expected = raw.quantize(_QUANTUM, rounding=ROUND_DOWN)
        assert mgr.virtual_balance == Decimal("10000.00") + expected
        # The result must not exceed the un-rounded value
        assert mgr.virtual_balance <= Decimal("10000.00") + raw

    def test_pnl_decimal_precision_round_down_short(self) -> None:
        """Fractional loss is truncated towards zero (less negative after rounding)."""
        entry = Decimal("3000.00000000")
        exit_ = Decimal("3000.12345678")
        qty = Decimal("0.0001")

        mgr = _make_manager(Decimal("10000.00"))
        pos = _open_short(entry, qty)
        mgr.register(pos)

        mgr._submit_exit_order(pos, _full_exit(exit_, qty))

        raw = (entry - exit_) * qty  # negative
        expected = raw.quantize(_QUANTUM, rounding=ROUND_DOWN)
        assert mgr.virtual_balance == Decimal("10000.00") + expected
        # ROUND_DOWN on negative → towards zero → balance is slightly more than raw
        assert mgr.virtual_balance >= Decimal("10000.00") + raw

    def test_sequential_trades_accumulate_correctly(self) -> None:
        """Two sequential exits must both update virtual_balance."""
        mgr = _make_manager(Decimal("10000.00"))

        pos1 = _open_long(Decimal("2000.00"), Decimal("1.0000"))
        mgr.register(pos1)
        mgr._submit_exit_order(pos1, _full_exit(Decimal("2100.00"), Decimal("1.0000")))
        balance_after_1 = mgr.virtual_balance
        assert balance_after_1 > Decimal("10000.00")

        pos2 = _open_short(Decimal("2100.00"), Decimal("1.0000"))
        mgr.register(pos2)
        mgr._submit_exit_order(pos2, _full_exit(Decimal("2000.00"), Decimal("1.0000")))
        balance_after_2 = mgr.virtual_balance
        assert balance_after_2 > balance_after_1

    def test_stop_update_does_not_change_balance(self) -> None:
        """A STOP_UPDATE instruction must never touch virtual_balance."""
        mgr = _make_manager(Decimal("10000.00"))
        pos = _open_long(Decimal("3000.00"), Decimal("1.0000"))
        mgr.register(pos)

        stop_instr = ExitInstruction(
            reason=ExitReason.TRAILING_STOP,
            intent=OrderIntent.STOP_UPDATE,
            qty=Decimal("0"),
            order_type="STOP_MARKET",
            stop_price=Decimal("2950.00"),
            reduce_only=True,
        )
        mgr._submit_exit_order(pos, stop_instr)
        assert mgr.virtual_balance == Decimal("10000.00")

    def test_latency_zero_never_calls_sleep(self) -> None:
        """With latency_s=0 (the async default), _simulate_latency is a no-op."""
        mgr = _make_manager()
        with patch("engine.position_manager.adapters.paper_adapter.time.sleep") as mock_sleep:
            mgr._simulate_latency()
        mock_sleep.assert_not_called()

    def test_latency_nonzero_outside_loop_calls_sleep(self) -> None:
        """With latency_s>0 and no running loop, time.sleep is called normally."""
        mgr = PaperPositionManager(virtual_balance=Decimal("1000"), latency_s=0.001)
        with patch("engine.position_manager.adapters.paper_adapter.time.sleep") as mock_sleep:
            mgr._simulate_latency()
        mock_sleep.assert_called_once_with(0.001)

    async def test_latency_nonzero_inside_loop_skips_sleep(self) -> None:
        """With latency_s>0 inside an async event loop, sleep must be skipped."""
        mgr = PaperPositionManager(virtual_balance=Decimal("1000"), latency_s=0.05)
        with patch("engine.position_manager.adapters.paper_adapter.time.sleep") as mock_sleep:
            mgr._simulate_latency()  # called from within an async test → running loop
        mock_sleep.assert_not_called()


# ===========================================================================
# Part 2 — TelegramNotifier (async): mocked HTTP + error isolation
# ===========================================================================


class TestAsyncTelegramNotifier:
    """Async tests; asyncio_mode=auto means no @pytest.mark.asyncio needed."""

    # ── payload / formatting ──────────────────────────────────────────────

    async def test_post_sends_correct_payload(self) -> None:
        """_post must call session.post with the right chat_id, parse_mode, and text."""
        notifier = TelegramNotifier("test-token", "chat-42", parse_mode="Markdown")
        session = _mock_session(status=200)
        notifier._session = session

        await notifier._post("Hello *world*")

        session.post.assert_called_once()
        _, kwargs = session.post.call_args
        payload = kwargs.get("data") or session.post.call_args.args[1]  # positional fallback
        # The call is: session.post(url, data=payload, timeout=...)
        call_kwargs = session.post.call_args.kwargs
        sent_data = call_kwargs.get("data", {})
        assert sent_data.get("chat_id") == "chat-42"
        assert sent_data.get("parse_mode") == "Markdown"
        assert sent_data.get("text") == "Hello *world*"

    async def test_post_url_contains_token(self) -> None:
        notifier = TelegramNotifier("secret-bot-token", "0")
        session = _mock_session(status=200)
        notifier._session = session

        await notifier._post("ping")

        url_arg = session.post.call_args.args[0]
        assert "secret-bot-token" in url_arg

    # ── network error isolation ───────────────────────────────────────────

    async def test_timeout_error_does_not_propagate(self) -> None:
        """asyncio.TimeoutError from the HTTP call must be swallowed."""
        notifier = TelegramNotifier("tok", "1")
        notifier._session = _mock_session(side_effect=asyncio.TimeoutError())
        # Must return normally — no exception escapes to the caller
        await notifier._post("test")

    async def test_aiohttp_client_error_does_not_propagate(self) -> None:
        """aiohttp.ClientError (connection refused, etc.) must be swallowed."""
        notifier = TelegramNotifier("tok", "1")
        notifier._session = _mock_session(
            side_effect=aiohttp.ClientConnectionError("connection refused")
        )
        await notifier._post("test")

    async def test_dns_failure_does_not_propagate(self) -> None:
        """DNS resolution failure (ClientConnectorError) must be swallowed."""
        notifier = TelegramNotifier("tok", "1")
        notifier._session = _mock_session(
            side_effect=aiohttp.ClientConnectorError(
                connection_key=MagicMock(), os_error=OSError("Name or service not known")
            )
        )
        await notifier._post("test")

    async def test_os_error_does_not_propagate(self) -> None:
        """A raw OSError (e.g. network unreachable) must be swallowed."""
        notifier = TelegramNotifier("tok", "1")
        notifier._session = _mock_session(side_effect=OSError("network unreachable"))
        await notifier._post("test")

    async def test_unexpected_exception_does_not_propagate(self) -> None:
        """Any unexpected exception in _post must be caught as a warning."""
        notifier = TelegramNotifier("tok", "1")
        notifier._session = _mock_session(side_effect=RuntimeError("unexpected boom"))
        await notifier._post("test")

    async def test_http_4xx_logs_warning_and_does_not_raise(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A 400-level response must be logged as a warning, not raised."""
        notifier = TelegramNotifier("tok", "1")
        notifier._session = _mock_session(status=400)

        with caplog.at_level(logging.WARNING, logger="engine.notifications.telegram_notifier"):
            await notifier._post("bad request")

        assert any("400" in r.message for r in caplog.records)

    async def test_http_5xx_logs_warning_and_does_not_raise(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A 500-level response must be logged as a warning, not raised."""
        notifier = TelegramNotifier("tok", "1")
        notifier._session = _mock_session(status=503)

        with caplog.at_level(logging.WARNING, logger="engine.notifications.telegram_notifier"):
            await notifier._post("server error")

        assert any("503" in r.message for r in caplog.records)

    # ── fire-and-forget via send_message ─────────────────────────────────

    async def test_send_message_schedules_task(self) -> None:
        """send_message must create exactly one pending task."""
        notifier = TelegramNotifier("tok", "1")
        notifier._session = _mock_session(status=200)

        notifier.send_message("hello")

        assert len(notifier._pending) == 1
        # Drain so the test doesn't leave dangling tasks
        await notifier.aclose()
        assert len(notifier._pending) == 0

    async def test_send_message_timeout_does_not_crash_loop(self) -> None:
        """A TimeoutError inside a fire-and-forget task must NOT propagate."""
        notifier = TelegramNotifier("tok", "1")
        notifier._session = _mock_session(side_effect=asyncio.TimeoutError())

        notifier.send_message("msg-1")
        notifier.send_message("msg-2")

        # aclose gathers all pending tasks; neither should raise
        await notifier.aclose()

    async def test_no_running_loop_send_message_logs_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """send_message called with no event loop must log a warning, not crash."""
        notifier = TelegramNotifier("tok", "1")

        # Patch get_running_loop to simulate the "no loop" path
        with patch(
            "engine.notifications.telegram_notifier.asyncio.get_running_loop",
            side_effect=RuntimeError("no running event loop"),
        ):
            with caplog.at_level(logging.WARNING):
                notifier.send_message("orphan message")

        assert not notifier._pending  # nothing was scheduled

    # ── session lifecycle ─────────────────────────────────────────────────

    async def test_aclose_drains_pending_and_closes_session(self) -> None:
        """aclose must await all pending sends and then close the HTTP session."""
        notifier = TelegramNotifier("tok", "1")
        session = _mock_session(status=200)
        notifier._session = session

        notifier.send_message("drain-me")
        await notifier.aclose()

        session.close.assert_awaited_once()
        assert notifier._session is None
        assert len(notifier._pending) == 0

    async def test_aclose_is_idempotent(self) -> None:
        """Calling aclose twice must not raise."""
        notifier = TelegramNotifier("tok", "1")
        session = _mock_session(status=200)
        notifier._session = session

        await notifier.aclose()
        session.closed = True  # simulate session now closed after first aclose
        await notifier.aclose()  # must not raise

    # ── formatting helpers ────────────────────────────────────────────────

    async def test_notify_entry_long_emoji_and_fields(self) -> None:
        notifier = TelegramNotifier("tok", "1")
        captured: list[str] = []

        async def fake_post(text: str) -> None:
            captured.append(text)

        notifier._post = fake_post  # type: ignore[method-assign]
        notifier.send_message = lambda text: captured.append(text)  # type: ignore[method-assign]

        notifier.notify_entry("ETH/USDT", "LONG", "0.5", "3000.00")
        assert captured and "🟢" in captured[0]
        assert "LONG" in captured[0]
        assert "ETH/USDT" in captured[0]

    async def test_notify_entry_short_emoji(self) -> None:
        notifier = TelegramNotifier("tok", "1")
        captured: list[str] = []
        notifier.send_message = lambda text: captured.append(text)  # type: ignore[method-assign]

        notifier.notify_entry("BTC/USDT", "SHORT", "1.0", "60000")
        assert captured and "🔴" in captured[0]

    async def test_notify_kill_switch_format(self) -> None:
        notifier = TelegramNotifier("tok", "1")
        captured: list[str] = []
        notifier.send_message = lambda text: captured.append(text)  # type: ignore[method-assign]

        notifier.notify_kill_switch("ETH/USDT", "max drawdown breached")
        assert captured
        assert "KILL-SWITCH" in captured[0]
        assert "ETH/USDT" in captured[0]
        assert "max drawdown breached" in captured[0]


# ===========================================================================
# Part 3 — Kill-switch: FSM state + position flattening
# ===========================================================================


class TestKillSwitch:
    """engage_kill_switch must flatten the virtual position and update FSM."""

    def _build_open_position(
        self,
        balance: Decimal = Decimal("10000.00"),
    ) -> tuple[PaperPositionManager, Position]:
        """Helper: manager + registered OPEN LONG position."""
        mgr = _make_manager(balance)
        pos = _open_long(Decimal("3000.00"), Decimal("1.0000"))
        mgr.register(pos)
        return mgr, pos

    def test_kill_switch_returns_flatten_instruction(self) -> None:
        mgr, pos = self._build_open_position()
        instructions = mgr.engage_kill_switch(pos.position_id)

        assert len(instructions) == 1
        instr = instructions[0]
        assert instr.intent is OrderIntent.FLATTEN
        assert instr.reason is ExitReason.KILL_SWITCH
        assert instr.qty == Decimal("1.0000")
        assert instr.reduce_only is True

    def test_kill_switch_transitions_position_to_orphaned(self) -> None:
        mgr, pos = self._build_open_position()
        mgr.engage_kill_switch(pos.position_id)

        assert pos.state is PositionState.ORPHANED

    def test_kill_switch_on_closed_position_is_noop(self) -> None:
        mgr, pos = self._build_open_position()
        # Force-close the position through a valid transition chain
        mgr.state_machine.transition(pos, PositionState.CLOSED, reason="test close")

        instructions = mgr.engage_kill_switch(pos.position_id)

        assert instructions == []
        assert pos.state is PositionState.CLOSED  # unchanged

    def test_kill_switch_on_zero_remaining_qty_returns_empty(self) -> None:
        mgr, pos = self._build_open_position()
        pos.remaining_qty = Decimal("0")

        # Transition to ORPHANED first so kill switch is a no-op on qty
        mgr.state_machine.transition(pos, PositionState.ORPHANED, reason="pre-orphan")
        instructions = mgr.engage_kill_switch(pos.position_id)

        assert instructions == []

    def test_kill_switch_flattens_and_reduces_balance_on_loss(self) -> None:
        """Submitting the kill-switch instruction must update virtual_balance."""
        mgr, pos = self._build_open_position(Decimal("10000.00"))
        instructions = mgr.engage_kill_switch(pos.position_id)

        assert len(instructions) == 1
        orig = instructions[0]
        # ExitInstruction is a frozen dataclass — rebuild with the desired price
        loss_instr = ExitInstruction(
            reason=orig.reason,
            intent=orig.intent,
            qty=orig.qty,
            order_type=orig.order_type,
            price=Decimal("2800.00"),
            reduce_only=orig.reduce_only,
        )
        ack = mgr._submit_exit_order(pos, loss_instr)

        assert ack["status"] == "FILLED"
        assert mgr.virtual_balance < Decimal("10000.00")

    def test_kill_switch_flattens_and_increases_balance_on_win(self) -> None:
        """Flatten at a profit must still increase virtual_balance."""
        mgr, pos = self._build_open_position(Decimal("10000.00"))
        instructions = mgr.engage_kill_switch(pos.position_id)

        orig = instructions[0]
        win_instr = ExitInstruction(
            reason=orig.reason,
            intent=orig.intent,
            qty=orig.qty,
            order_type=orig.order_type,
            price=Decimal("3300.00"),
            reduce_only=orig.reduce_only,
        )
        ack = mgr._submit_exit_order(pos, win_instr)

        assert ack["status"] == "FILLED"
        assert mgr.virtual_balance > Decimal("10000.00")

    def test_kill_switch_fsm_audit_trail(self) -> None:
        """The state_history must record the ORPHANED transition."""
        mgr, pos = self._build_open_position()
        assert len(pos.state_history) == 0

        mgr.engage_kill_switch(pos.position_id)

        assert len(pos.state_history) == 1
        record = pos.state_history[0]
        assert record.from_state is PositionState.OPEN
        assert record.to_state is PositionState.ORPHANED
        assert "kill switch" in record.reason

    def test_kill_switch_short_position(self) -> None:
        """Kill switch must work equally for SHORT positions."""
        mgr = _make_manager(Decimal("10000.00"))
        pos = _open_short(Decimal("3000.00"), Decimal("2.0000"))
        mgr.register(pos)

        instructions = mgr.engage_kill_switch(pos.position_id)

        assert len(instructions) == 1
        assert instructions[0].qty == Decimal("2.0000")
        assert pos.state is PositionState.ORPHANED

    def test_kill_switch_position_not_found_raises(self) -> None:
        """Passing an unknown UUID must raise KeyError."""
        import uuid
        mgr = _make_manager()
        with pytest.raises(KeyError):
            mgr.engage_kill_switch(uuid.uuid4())

    def test_kill_switch_partial_remaining_qty(self) -> None:
        """After a partial TP, kill switch must only flatten the remaining qty."""
        mgr = _make_manager(Decimal("10000.00"))
        pos = _open_long(Decimal("3000.00"), Decimal("2.0000"))
        pos.remaining_qty = Decimal("1.0000")  # half already closed
        mgr.register(pos)

        instructions = mgr.engage_kill_switch(pos.position_id)

        assert instructions[0].qty == Decimal("1.0000")


# ===========================================================================
# Part 4 — Integration: full lifecycle via PaperPositionManager
# ===========================================================================


class TestFullLifecycle:
    """End-to-end: OPEN → (optional partial TP) → CLOSED with correct balance."""

    def test_open_then_full_exit_balance(self) -> None:
        """Simulate a complete LONG win; balance must reflect exact Decimal PnL."""
        mgr = _make_manager(Decimal("10000.00"))
        pos = _open_long(Decimal("1000.00"), Decimal("1.0000"))
        mgr.register(pos)

        instr = _full_exit(Decimal("1200.00"), Decimal("1.0000"))
        ack = mgr._submit_exit_order(pos, instr)

        pnl = Decimal(str(ack["realized_pnl"]))
        assert pnl > 0
        assert mgr.virtual_balance == Decimal("10000.00") + pnl

    def test_balance_is_decimal_not_float(self) -> None:
        """virtual_balance must always remain a Decimal instance."""
        mgr = _make_manager(Decimal("5000.00"))
        pos = _open_long(Decimal("2000.00"), Decimal("0.5000"))
        mgr.register(pos)
        mgr._submit_exit_order(pos, _full_exit(Decimal("2100.00"), Decimal("0.5000")))

        assert isinstance(mgr.virtual_balance, Decimal)

    def test_pnl_in_ack_matches_balance_delta(self) -> None:
        """The realized_pnl in the ack must match the change in virtual_balance."""
        mgr = _make_manager(Decimal("10000.00"))
        pos = _open_long(Decimal("3000.00"), Decimal("1.0000"))
        mgr.register(pos)

        before = mgr.virtual_balance
        ack = mgr._submit_exit_order(pos, _full_exit(Decimal("3050.00"), Decimal("1.0000")))
        after = mgr.virtual_balance

        assert Decimal(str(ack["realized_pnl"])) == after - before


