"""
Stateless ensemble exit orchestrator.

Architecture D (Normal / Choppy) — Partial take-profit first, then Chandelier.
Architecture C (Strong Trend)    — Chandelier trailing only (ride the trend).

Emits instructions; never submits exchange orders and never mutates
position state (except returning suggested stop updates for the manager).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Decimal
from typing import Sequence

from engine.position_manager.models import (
    ExitReason,
    OrderIntent,
    Position,
    PositionSide,
    PositionState,
)
from engine.regime import MarketRegime

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExitInstruction:
    """
    Imperative instruction for the PositionManager / exchange adapter.

    ``UPDATE_STOP`` instructions carry a new ``stop_price`` only
    (qty may be zero). Partial / full exits carry a positive ``qty``.
    """

    reason: ExitReason
    intent: OrderIntent
    qty: Decimal
    order_type: str  # "MARKET" | "STOP_MARKET" | "LIMIT"
    price: Decimal | None = None
    stop_price: Decimal | None = None
    reduce_only: bool = True
    generated_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.generated_at is None:
            object.__setattr__(
                self,
                "generated_at",
                datetime.now(timezone.utc),
            )


class ExitOrchestrator:
    """
    Evaluates market data against an open position and returns instructions.

    Stateless: all inputs are passed explicitly; no internal position cache.
    Regime is supplied per call via ``regime_state`` — never cached.
    """

    def __init__(
        self,
        *,
        partial_tp_fraction: Decimal = Decimal("0.5"),
        chandelier_multiplier: Decimal = Decimal("3"),
        qty_precision: int = 8,
        price_precision: int = 8,
    ) -> None:
        if not (Decimal("0") < partial_tp_fraction <= Decimal("1")):
            raise ValueError("partial_tp_fraction must be in (0, 1]")
        self._partial_tp_fraction = partial_tp_fraction
        self._chandelier_multiplier = chandelier_multiplier
        self._qty_precision = qty_precision
        self._price_precision = price_precision

    # ------------------------------------------------------------------
    # Public evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        position: Position,
        current_price: Decimal,
        bar_highs: Sequence[Decimal],
        atr_value: Decimal,
        *,
        bar_lows: Sequence[Decimal] | None = None,
        regime_state: MarketRegime | None = None,
    ) -> list[ExitInstruction]:
        """
        Ensemble exit evaluation driven by ``regime_state``.

        - ``MarketRegime.TREND`` (Architecture C / Bull Run): Chandelier only —
          skip Partial TP so upside is not capped.
        - ``MarketRegime.MEAN_REVERSION`` or ``None`` (Architecture D /
          Normal / Choppy): Partial TP first; if it fires, return immediately
          (same-bar rule); otherwise evaluate Chandelier.

        Returns an empty list when no action is required.
        """
        state = PositionState(position.state)
        if state not in (PositionState.OPEN, PositionState.PARTIALLY_CLOSED):
            return []

        instructions: list[ExitInstruction] = []

        # Architecture C: strong trend — ride with Chandelier only
        if regime_state is MarketRegime.TREND:
            trail = self.evaluate_chandelier_trail(
                position,
                bar_highs,
                atr_value,
                bar_lows=bar_lows,
            )
            if trail is not None:
                instructions.append(trail)
            return instructions

        # Architecture D: normal / choppy — Partial TP then Chandelier
        if not position.partial_tp_fired:
            partial = self.evaluate_partial_tp(position, current_price)
            if partial is not None:
                instructions.append(partial)
                return instructions

        trail = self.evaluate_chandelier_trail(
            position,
            bar_highs,
            atr_value,
            bar_lows=bar_lows,
        )
        if trail is not None:
            instructions.append(trail)

        return instructions

    # ------------------------------------------------------------------
    # Leg 1 — Partial take-profit
    # ------------------------------------------------------------------

    def evaluate_partial_tp(
        self,
        position: Position,
        current_price: Decimal,
    ) -> ExitInstruction | None:
        """
        If ``current_price`` crosses ``partial_tp_price`` and the leg has
        not fired, return a partial exit instruction.
        """
        if position.partial_tp_fired:
            return None
        if position.partial_tp_price is None:
            return None

        tp = position.partial_tp_price
        side = PositionSide(position.side)
        crossed = (
            (side is PositionSide.LONG and current_price >= tp)
            or (side is PositionSide.SHORT and current_price <= tp)
        )
        if not crossed:
            return None

        qty_quantum = Decimal(10) ** -self._qty_precision
        close_qty = (position.remaining_qty * self._partial_tp_fraction).quantize(
            qty_quantum,
            rounding=ROUND_DOWN,
        )
        if close_qty <= 0:
            logger.warning(
                "[%s] Partial TP crossed but close_qty rounds to 0 — skipping",
                position.position_id,
            )
            return None

        logger.info(
            "[%s] Partial TP: price=%s tp=%s qty=%s",
            position.position_id,
            current_price,
            tp,
            close_qty,
        )
        return ExitInstruction(
            reason=ExitReason.PARTIAL_TP,
            intent=OrderIntent.PARTIAL_EXIT,
            qty=close_qty,
            order_type="MARKET",
            price=current_price,
            reduce_only=True,
        )

    # ------------------------------------------------------------------
    # Leg 2 — Chandelier trailing stop (ratchet)
    # ------------------------------------------------------------------

    def evaluate_chandelier_trail(
        self,
        position: Position,
        bar_highs: Sequence[Decimal],
        atr_value: Decimal,
        *,
        bar_lows: Sequence[Decimal] | None = None,
    ) -> ExitInstruction | None:
        """
        Compute chandelier stop = ``max(highs) - ATR × mult`` (long)
        or ``min(lows) + ATR × mult`` (short).

        Enforces the ratchet rule: stop only moves in the profit direction.
        Returns an ``UPDATE_STOP`` instruction when the stop tightens;
        ``None`` when unchanged.
        """
        if not bar_highs:
            raise ValueError("bar_highs must not be empty")
        if atr_value <= 0:
            raise ValueError(f"atr_value must be > 0, got {atr_value}")

        side = PositionSide(position.side)
        price_quantum = Decimal(10) ** -self._price_precision
        atr_offset = atr_value * self._chandelier_multiplier

        if side is PositionSide.LONG:
            candidate = (max(bar_highs) - atr_offset).quantize(
                price_quantum,
                rounding=ROUND_DOWN,
            )
        else:
            lows = bar_lows if bar_lows is not None else bar_highs
            if not lows:
                raise ValueError("bar_lows must not be empty for SHORT trail")
            candidate = (min(lows) + atr_offset).quantize(
                price_quantum,
                rounding=ROUND_DOWN,
            )

        current_stop = position.current_stop_price
        if current_stop is None:
            # First trail: adopt candidate unconditionally
            effective = candidate
        elif side is PositionSide.LONG:
            # Ratchet up only
            effective = max(candidate, current_stop)
        else:
            # Ratchet down only
            effective = min(candidate, current_stop)

        if current_stop is not None and effective == current_stop:
            return None

        logger.debug(
            "[%s] Chandelier ratchet: %s → %s",
            position.position_id,
            current_stop,
            effective,
        )
        return ExitInstruction(
            reason=ExitReason.TRAILING_STOP,
            intent=OrderIntent.STOP_UPDATE,
            qty=Decimal("0"),
            order_type="STOP_MARKET",
            stop_price=effective,
            reduce_only=True,
        )
