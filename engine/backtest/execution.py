"""Realistic fill price and fee helpers for the backtester."""

from __future__ import annotations

from engine.config import BacktestConfig
from engine.signals.types import Direction


def apply_slippage(
    price: float,
    direction: Direction,
    slippage: float,
    *,
    is_entry: bool,
) -> float:
    """Adjust price for adverse slippage on the fill side.

    Buy side (entry LONG / exit SHORT): price * (1 + slippage).
    Sell side (entry SHORT / exit LONG): price * (1 - slippage).
    """
    if direction not in (Direction.LONG, Direction.SHORT):
        raise ValueError(f"direction must be LONG or SHORT, got {direction}")

    buying = (is_entry and direction is Direction.LONG) or (
        not is_entry and direction is Direction.SHORT
    )
    if buying:
        return price * (1.0 + slippage)
    return price * (1.0 - slippage)


def fee_amount(notional: float, fee_rate: float) -> float:
    """Transaction fee on absolute notional."""
    return abs(notional) * fee_rate


def fill_price(
    open_price: float,
    direction: Direction,
    config: BacktestConfig,
    *,
    is_entry: bool,
) -> float:
    """Compute execution fill from bar open under ``execution_price`` policy."""
    if config.execution_price != "next_open":
        raise ValueError(
            f"unsupported execution_price: {config.execution_price!r}"
        )
    return apply_slippage(
        open_price,
        direction,
        config.slippage,
        is_entry=is_entry,
    )
