"""Strategy name → class factory for the ATR backtester path."""

from __future__ import annotations

from typing import Type

from engine.strategies.base import BaseStrategy
from engine.strategies.donchian_atr import DonchianAtrStrategy
from engine.strategies.ema_rsi import EmaRsiStrategy

STRATEGIES: dict[str, Type[BaseStrategy]] = {
    "ema_rsi": EmaRsiStrategy,
    "donchian_atr": DonchianAtrStrategy,
}


def strategy_names() -> list[str]:
    """Registered strategy names in stable order."""
    return sorted(STRATEGIES)


def create_strategy(name: str, **kwargs: object) -> BaseStrategy:
    """Instantiate a registered strategy by name."""
    try:
        cls = STRATEGIES[name]
    except KeyError as exc:
        known = ", ".join(strategy_names())
        raise ValueError(f"unknown strategy: {name!r} (known: {known})") from exc
    return cls(**kwargs)  # type: ignore[arg-type]
