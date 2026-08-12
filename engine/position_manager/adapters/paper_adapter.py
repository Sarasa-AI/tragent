"""
Paper (simulated) exchange adapter for PositionManager.

Maintains a virtual USDT wallet and returns immediate fill acknowledgements
so the Risk Engine / FSM / reconciliation pillars stay the sole authorities
over Position state.
"""

from __future__ import annotations

import asyncio
import logging
import time
from decimal import ROUND_DOWN, Decimal
from typing import Any
from uuid import uuid4

# Quantize PnL to sub-satoshi precision; ROUND_DOWN is conservative (never
# creates money from rounding artefacts).
_PNL_QUANTUM = Decimal("0.00000001")

from engine.position_manager.exit_orchestrator import ExitInstruction
from engine.position_manager.manager import PositionManager
from engine.position_manager.models import OrderIntent, Position, PositionSide, PositionState
from engine.position_manager.reconciliation import ExchangePositionSnapshot

logger = logging.getLogger(__name__)


class PaperPositionManager(PositionManager):
    """
    Deterministic paper-trading adapter.

    Wallet model is futures-style: entry does not deduct notional; realized
    PnL is applied to ``virtual_balance`` on exit fills only.
    """

    def __init__(
        self,
        *,
        virtual_balance: Decimal = Decimal("1000.00"),
        latency_s: float = 0.1,
        **kwargs: Any,
    ) -> None:
        if not isinstance(virtual_balance, Decimal):
            raise TypeError("virtual_balance must be Decimal, not float")
        super().__init__(**kwargs)
        self.virtual_balance = virtual_balance
        self._latency_s = latency_s

    # ------------------------------------------------------------------
    # Equity helper (concrete; not part of the base ABC)
    # ------------------------------------------------------------------

    def _get_account_equity(self) -> Decimal:
        """Return current virtual USDT equity for sizing callers."""
        return self.virtual_balance

    def get_account_equity(self) -> Decimal:
        """Public alias for ``_get_account_equity``."""
        return self._get_account_equity()

    # ------------------------------------------------------------------
    # Exchange-adapter hooks
    # ------------------------------------------------------------------

    def _submit_entry_order(
        self,
        position: Position,
        qty: Decimal,
        estimated_price: Decimal,
    ) -> dict[str, Any]:
        self._simulate_latency()
        order_id = f"paper-entry-{uuid4()}"
        logger.debug(
            "paper entry fill symbol=%s qty=%s price=%s order_id=%s",
            position.symbol,
            qty,
            estimated_price,
            order_id,
        )
        return {
            "exchange_order_id": order_id,
            "client_order_id": order_id,
            "status": "FILLED",
            "filled_qty": qty,
            "avg_fill_price": estimated_price,
            "remaining_qty": Decimal("0"),
        }

    def _submit_exit_order(
        self,
        position: Position,
        instruction: ExitInstruction,
    ) -> dict[str, Any]:
        self._simulate_latency()

        if instruction.intent == OrderIntent.STOP_UPDATE:
            order_id = f"paper-stop-{uuid4()}"
            logger.debug(
                "paper stop update symbol=%s stop=%s order_id=%s",
                position.symbol,
                instruction.stop_price,
                order_id,
            )
            return {
                "exchange_order_id": order_id,
                "client_order_id": order_id,
                "status": "NEW",
                "filled_qty": Decimal("0"),
                "avg_fill_price": None,
                "remaining_qty": Decimal("0"),
                "intent": instruction.intent.value,
                "stop_price": instruction.stop_price,
            }

        exit_price = self._resolve_exit_price(position, instruction)
        qty = instruction.qty
        pnl = self._realized_pnl(position.side, position.entry_price, exit_price, qty)
        self.virtual_balance += pnl

        order_id = f"paper-exit-{uuid4()}"
        logger.debug(
            "paper exit fill symbol=%s qty=%s price=%s pnl=%s balance=%s order_id=%s",
            position.symbol,
            qty,
            exit_price,
            pnl,
            self.virtual_balance,
            order_id,
        )
        return {
            "exchange_order_id": order_id,
            "client_order_id": order_id,
            "status": "FILLED",
            "filled_qty": qty,
            "avg_fill_price": exit_price,
            "remaining_qty": Decimal("0"),
            "realized_pnl": pnl,
        }

    def _cancel_order(self, position: Position, order_id: str) -> bool:
        self._simulate_latency()
        logger.debug(
            "paper cancel symbol=%s order_id=%s",
            position.symbol,
            order_id,
        )
        return True

    def _fetch_position_snapshot(self, symbol: str) -> ExchangePositionSnapshot:
        self._simulate_latency()
        for position in self._positions.values():
            if position.symbol != symbol:
                continue
            if position.state == PositionState.CLOSED:
                continue
            return ExchangePositionSnapshot(
                symbol=symbol,
                side=position.side,
                qty=position.remaining_qty,
                avg_entry_price=position.entry_price,
            )
        return ExchangePositionSnapshot(
            symbol=symbol,
            side=None,
            qty=Decimal("0"),
            avg_entry_price=None,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _simulate_latency(self) -> None:
        if self._latency_s <= 0:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # No running event loop — safe to block synchronously.
            time.sleep(self._latency_s)
        else:
            # We are inside an async event loop: time.sleep would starve it.
            # Callers in async contexts must pass latency_s=0 and inject delay
            # with ``await asyncio.sleep(x)`` explicitly if needed.
            logger.warning(
                "PaperPositionManager._simulate_latency called from an async "
                "event loop (latency_s=%s). Skipping blocking sleep to prevent "
                "event-loop starvation. Use latency_s=0 in async mode.",
                self._latency_s,
            )

    @staticmethod
    def _resolve_exit_price(
        position: Position,
        instruction: ExitInstruction,
    ) -> Decimal:
        if instruction.price is not None:
            return instruction.price
        if instruction.stop_price is not None:
            return instruction.stop_price
        return position.entry_price

    @staticmethod
    def _realized_pnl(
        side: PositionSide,
        entry_price: Decimal,
        exit_price: Decimal,
        qty: Decimal,
    ) -> Decimal:
        """Calculate realized PnL and quantize with ROUND_DOWN.

        ROUND_DOWN truncates towards zero, so wins are never overstated and
        losses are never understated — the conservative direction for both.
        """
        if side == PositionSide.LONG:
            raw = (exit_price - entry_price) * qty
        else:
            raw = (entry_price - exit_price) * qty
        return raw.quantize(_PNL_QUANTUM, rounding=ROUND_DOWN)
