"""Performance metrics for the 15m architecture.

All inputs are already net of fee and slippage — see
``architectures_15m.backtest``. There is no gross variant, deliberately: a 15m
system's gross numbers are not informative and quoting them invites the
comparison that makes a cost-fragile strategy look viable.

``trades_per_day`` is reported because it is the whole point of moving to 15m
*and* the main way the move fails: more trades means proportionally more cost
paid, so a rising trade count with a falling expectancy is the signature of a
system trading itself into the fee schedule.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from architectures_15m import BARS_PER_DAY
from architectures_15m.backtest import TradeLedger


@dataclass(frozen=True)
class Metrics15m:
    """Summary statistics for one set of closed trades."""

    n_trades: int
    expectancy_r: float
    win_rate: float
    profit_factor: float
    max_drawdown_pct: float
    total_return_pct: float
    avg_bars_held: float
    trades_per_day: float
    gross_profit: float
    gross_loss: float
    #: Fraction of trades whose partial take-profit filled. ``m15_trail`` always
    #: reports 0.0; for ``m15_partial_tp`` a value near 0 means the 1R scale-out
    #: essentially never triggers and the two architectures have collapsed into
    #: each other.
    partial_fill_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _max_drawdown_pct(curve: np.ndarray) -> float:
    """Largest peak-to-trough decline of an equity curve, in percent.

    Measured on the closed-trade equity curve, not bar-by-bar mark-to-market:
    open-trade excursion is not counted. This is the same convention the 4h track
    uses, so the shared 25% ceiling means the same thing on both.
    """
    if curve.shape[0] == 0:
        return 0.0
    peaks = np.maximum.accumulate(curve)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdowns = np.where(peaks > 0.0, (peaks - curve) / peaks, 0.0)
    worst = float(np.nanmax(drawdowns)) if drawdowns.size else 0.0
    return worst * 100.0


EMPTY_METRICS = Metrics15m(
    n_trades=0,
    expectancy_r=0.0,
    win_rate=0.0,
    profit_factor=0.0,
    max_drawdown_pct=0.0,
    total_return_pct=0.0,
    avg_bars_held=0.0,
    trades_per_day=0.0,
    gross_profit=0.0,
    gross_loss=0.0,
    partial_fill_rate=0.0,
)


def compute_metrics(ledger: TradeLedger) -> Metrics15m:
    """Summarize a trade ledger."""
    n = ledger.n_trades
    if n == 0:
        return EMPTY_METRICS

    pnl = ledger.pnl
    wins = pnl[pnl > 0.0]
    losses = pnl[pnl < 0.0]
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())

    if gross_loss > 0.0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = math.inf
    else:
        profit_factor = 0.0

    curve = ledger.equity_curve()
    total_return_pct = 0.0
    if ledger.initial_equity > 0.0:
        total_return_pct = (curve[-1] / ledger.initial_equity - 1.0) * 100.0

    days = max(ledger.n_bars / BARS_PER_DAY, 1e-9)

    return Metrics15m(
        n_trades=n,
        expectancy_r=float(ledger.r.mean()),
        win_rate=float(wins.shape[0] / n),
        profit_factor=profit_factor,
        max_drawdown_pct=_max_drawdown_pct(curve),
        total_return_pct=total_return_pct,
        avg_bars_held=float(ledger.bars.mean()),
        trades_per_day=float(n / days),
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        partial_fill_rate=float(ledger.partial.sum() / n),
    )


def combine_metrics(ledgers: list[TradeLedger]) -> Metrics15m:
    """Pool several folds' ledgers into one aggregate.

    R multiples pool directly because each is already normalized by its own
    trade's risk. Currency figures are pooled by chaining each fold's return onto
    a single notional so the drawdown is measured on one continuous curve rather
    than being the max of per-fold drawdowns.
    """
    ledgers = [ledger for ledger in ledgers if ledger.n_trades > 0]
    if not ledgers:
        return EMPTY_METRICS

    r = np.concatenate([ledger.r for ledger in ledgers])
    pnl_parts: list[np.ndarray] = []
    equity_parts: list[np.ndarray] = []
    bars_parts: list[np.ndarray] = []
    partial_parts: list[np.ndarray] = []
    total_bars = 0
    base = ledgers[0].initial_equity
    running = base

    for ledger in ledgers:
        scale = running / ledger.initial_equity if ledger.initial_equity > 0.0 else 1.0
        scaled_pnl = ledger.pnl * scale
        pnl_parts.append(scaled_pnl)
        equity_parts.append(running + np.cumsum(scaled_pnl))
        bars_parts.append(ledger.bars)
        partial_parts.append(ledger.partial)
        running = float(equity_parts[-1][-1])
        total_bars += ledger.n_bars

    pnl = np.concatenate(pnl_parts)
    curve = np.concatenate(([base], np.concatenate(equity_parts)))
    bars = np.concatenate(bars_parts)
    partial = np.concatenate(partial_parts)

    wins = pnl[pnl > 0.0]
    losses = pnl[pnl < 0.0]
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())
    if gross_loss > 0.0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = math.inf
    else:
        profit_factor = 0.0

    n = int(r.shape[0])
    days = max(total_bars / BARS_PER_DAY, 1e-9)

    return Metrics15m(
        n_trades=n,
        expectancy_r=float(r.mean()),
        win_rate=float(wins.shape[0] / n),
        profit_factor=profit_factor,
        max_drawdown_pct=_max_drawdown_pct(curve),
        total_return_pct=(curve[-1] / base - 1.0) * 100.0 if base > 0.0 else 0.0,
        avg_bars_held=float(bars.mean()),
        trades_per_day=float(n / days),
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        partial_fill_rate=float(partial.sum() / n),
    )


def wfo_efficiency(train_expectancy_r: float, test_expectancy_r: float) -> float:
    """OOS expectancy divided by IS expectancy; NaN when IS is non-positive.

    Same definition as the 4h ``wfo_efficiency_ratio``. Above 1.0 the OOS result
    beat the in-sample result, which is implausible for an honest strategy and is
    flagged — but see ``architectures_15m/leakage.py`` for the standing caveat
    that selection-on-the-test-set produces the same symptom.
    """
    if train_expectancy_r <= 0.0:
        return float("nan")
    return test_expectancy_r / train_expectancy_r


__all__ = [
    "EMPTY_METRICS",
    "Metrics15m",
    "combine_metrics",
    "compute_metrics",
    "wfo_efficiency",
]
