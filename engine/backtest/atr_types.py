"""Result types for the ATR-risk backtester (Phase 2 path)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

ExitMode = Literal["fixed_rr", "chandelier", "partial_tp"]
ExitReason = Literal["stop", "target", "signal", "partial_tp"]
Side = Literal["long", "short"]

VALID_EXIT_MODES: frozenset[str] = frozenset({"fixed_rr", "chandelier", "partial_tp"})


@dataclass(frozen=True)
class AtrTrade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    side: Side
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    pnl_pct: float
    r_multiple: float
    fees_paid: float
    exit_reason: ExitReason
    stop_distance: float


@dataclass
class AtrBacktestResult:
    """Full ATR-backtester output including trade log and risk metrics."""

    trades: pd.DataFrame
    equity_curve: list[float]
    total_trades: int
    win_rate: float
    net_profit_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    profit_factor: float
    expectancy_pct: float
    expectancy_r: float
    trade_records: list[AtrTrade] = field(default_factory=list)
    exit_mode: ExitMode = "fixed_rr"
    atr_mult_trail: float | None = None
