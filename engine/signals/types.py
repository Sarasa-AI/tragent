"""Signal types and enums."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd


class Direction(Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


@dataclass(frozen=True)
class Signal:
    timestamp: pd.Timestamp
    symbol: str
    timeframe: str
    direction: Direction
    strength: float
    reason: str
    indicator_snapshot: dict[str, float]

    def __post_init__(self) -> None:
        if not 0.0 <= self.strength <= 1.0:
            raise ValueError(f"strength must be in [0, 1], got {self.strength}")
