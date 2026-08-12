"""Abstract strategy contract for the ATR backtester path."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum

import pandas as pd


class Signal(Enum):
    """Discrete trading action for class-based strategies."""

    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class BaseStrategy(ABC):
    """
    Strategy interface used by ``engine.backtest.atr_engine.Backtester``.

    CRITICAL CONTRACT — anti look-ahead bias
    ----------------------------------------
    ``generate_signal`` must only use the ``df`` argument as given. It must
    NEVER assume access to bars beyond the last row of ``df``. The caller
    (Backtester) is responsible for slicing to ``df.iloc[:i+1]`` so that the
    last bar is the currently closed candle. Implementing strategies that
    peek at future rows (or rely on precomputed columns that include future
    data) is the #1 source of look-ahead bias bugs.
    """

    def __init__(self, **kwargs: object) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)

    @abstractmethod
    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Return BUY / SELL / HOLD for the last bar of ``df`` only."""
