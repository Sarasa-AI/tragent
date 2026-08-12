"""Pure financial metrics for backtest equity and trades."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from engine.backtest.types import Trade


def total_return(equity_series: pd.Series) -> float:
    """Total return from first to last equity value."""
    if len(equity_series) < 2:
        return 0.0
    first = float(equity_series.iloc[0])
    last = float(equity_series.iloc[-1])
    if first == 0.0:
        return 0.0
    return (last / first) - 1.0


def sharpe_ratio(returns_series: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Unannualized Sharpe: (mean - rf) / std; empty or zero-vol -> 0.0."""
    if len(returns_series) == 0:
        return 0.0
    excess = returns_series.astype(float) - risk_free_rate
    std = float(excess.std(ddof=0))
    if math.isnan(std) or std < 1e-12:
        return 0.0
    return float(excess.mean()) / std


def periods_per_year_from_timestamps(timestamps: Sequence[pd.Timestamp] | pd.Series) -> float:
    """Infer annualization factor from median bar spacing (seconds)."""
    ts = pd.Series(list(timestamps))
    if len(ts) < 2:
        return 1.0
    deltas = ts.sort_values().diff().dropna()
    if deltas.empty:
        return 1.0
    median_seconds = float(deltas.dt.total_seconds().median())
    if median_seconds <= 0.0 or math.isnan(median_seconds):
        return 1.0
    return (365.0 * 24.0 * 3600.0) / median_seconds


def annualized_sharpe_ratio(
    returns_series: pd.Series,
    timestamps: Sequence[pd.Timestamp] | pd.Series,
    risk_free_rate: float = 0.0,
) -> float:
    """Sharpe annualized via median bar Δ: mean/std * sqrt(periods_per_year)."""
    base = sharpe_ratio(returns_series, risk_free_rate=risk_free_rate)
    if base == 0.0:
        return 0.0
    return base * math.sqrt(periods_per_year_from_timestamps(timestamps))


def sortino_ratio(
    returns_series: pd.Series,
    timestamps: Sequence[pd.Timestamp] | pd.Series | None = None,
    risk_free_rate: float = 0.0,
) -> float:
    """
    Sortino: mean excess / downside deviation, annualized when timestamps given.

    Downside deviation uses only negative returns (ddof=0). Empty/zero → 0.0.
    """
    if len(returns_series) == 0:
        return 0.0
    excess = returns_series.astype(float) - risk_free_rate
    downside = excess[excess < 0.0]
    if len(downside) == 0:
        return 0.0
    down_std = float(downside.std(ddof=0))
    if math.isnan(down_std) or down_std < 1e-12:
        return 0.0
    ratio = float(excess.mean()) / down_std
    if timestamps is not None:
        ratio *= math.sqrt(periods_per_year_from_timestamps(timestamps))
    return ratio


def max_drawdown(equity_series: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (negative or zero)."""
    if len(equity_series) == 0:
        return 0.0
    equity = equity_series.astype(float)
    peak = equity.cummax()
    drawdown = (equity / peak) - 1.0
    return float(drawdown.min())


def max_drawdown_pct(equity_curve: Sequence[float]) -> float:
    """Peak-to-trough drawdown as a positive percentage of peak."""
    if not equity_curve:
        return 0.0
    dd = max_drawdown(pd.Series(equity_curve, dtype=float))
    return abs(dd) * 100.0


def win_rate(trades: list[Trade]) -> float:
    """Fraction of trades with positive net_pnl."""
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t.net_pnl > 0.0)
    return wins / len(trades)


def profit_factor(trades: list[Trade]) -> float:
    """Gross wins / abs(gross losses) on net_pnl; no losses -> inf if wins else 0."""
    if not trades:
        return 0.0
    wins = sum(t.net_pnl for t in trades if t.net_pnl > 0.0)
    losses = sum(t.net_pnl for t in trades if t.net_pnl < 0.0)
    if losses == 0.0:
        return math.inf if wins > 0.0 else 0.0
    return wins / abs(losses)


def profit_factor_from_pnls(pnls: Sequence[float]) -> float:
    """
    Gross profit / gross loss on a sequence of trade PnLs.

    Zero losses with positive wins → ``math.inf`` (documented sentinel; never raises).
    """
    if not pnls:
        return 0.0
    wins = sum(p for p in pnls if p > 0.0)
    losses = sum(p for p in pnls if p < 0.0)
    if losses == 0.0:
        return math.inf if wins > 0.0 else 0.0
    return wins / abs(losses)


def expectancy_pct(pnl_pcts: Sequence[float]) -> float:
    """Average PnL % per trade."""
    if not pnl_pcts:
        return 0.0
    return float(np.mean(np.asarray(pnl_pcts, dtype=float)))


def expectancy_r(r_multiples: Sequence[float]) -> float:
    """Average R-multiple per trade (risk-normalized expectancy)."""
    if not r_multiples:
        return 0.0
    return float(np.mean(np.asarray(r_multiples, dtype=float)))
