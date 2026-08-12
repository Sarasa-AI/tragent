"""Immutable backtest result types."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from engine.signals.types import Direction


@dataclass(frozen=True)
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    symbol: str
    direction: Direction
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    net_pnl: float
    fee: float
    reason: str


@dataclass(frozen=True)
class Position:
    symbol: str
    direction: Direction
    entry_price: float
    size: float
    entry_time: pd.Timestamp


@dataclass(frozen=True)
class BacktestResult:
    trades: list[Trade]
    equity_curve: pd.Series
    metrics: dict[str, float]
