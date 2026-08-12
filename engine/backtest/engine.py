"""Chronological backtest engine with next-open execution."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from engine.backtest.execution import fee_amount, fill_price
from engine.backtest.metrics import (
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    total_return,
    win_rate,
)
from engine.backtest.types import BacktestResult, Position, Trade
from engine.config import BacktestConfig
from engine.signals.types import Direction, Signal


@dataclass
class _OpenLeg:
    """Mutable bookkeeping for an open position including entry fee paid."""

    position: Position
    entry_fee: float
    reason: str


def _index_signals(signals: list[Signal]) -> dict[pd.Timestamp, Signal]:
    """Last signal per timestamp wins."""
    by_ts: dict[pd.Timestamp, Signal] = {}
    for signal in signals:
        by_ts[pd.Timestamp(signal.timestamp)] = signal
    return by_ts


def _gross_pnl(direction: Direction, entry: float, exit_: float, size: float) -> float:
    if direction is Direction.LONG:
        return (exit_ - entry) * size
    return (entry - exit_) * size


def _unrealized(position: Position, close_price: float) -> float:
    return _gross_pnl(position.direction, position.entry_price, close_price, position.size)


def _mark_equity(cash: float, leg: _OpenLeg | None, close_price: float) -> float:
    if leg is None:
        return cash
    entry_notional = leg.position.entry_price * leg.position.size
    return cash + entry_notional + _unrealized(leg.position, close_price)


def _close_leg(
    leg: _OpenLeg,
    *,
    exit_price: float,
    exit_time: pd.Timestamp,
    fee_rate: float,
    reason: str,
    cash: float,
) -> tuple[Trade, float]:
    """Close position; return trade and updated cash."""
    pos = leg.position
    exit_fee = fee_amount(exit_price * pos.size, fee_rate)
    total_fee = leg.entry_fee + exit_fee
    pnl = _gross_pnl(pos.direction, pos.entry_price, exit_price, pos.size)
    net_pnl = pnl - total_fee

    # On entry, cash had notional + entry_fee deducted. Release notional + pnl; pay exit_fee.
    entry_notional = pos.entry_price * pos.size
    new_cash = cash + entry_notional + pnl - exit_fee

    trade = Trade(
        entry_time=pos.entry_time,
        exit_time=exit_time,
        symbol=pos.symbol,
        direction=pos.direction,
        entry_price=pos.entry_price,
        exit_price=exit_price,
        size=pos.size,
        pnl=pnl,
        net_pnl=net_pnl,
        fee=total_fee,
        reason=reason,
    )
    return trade, new_cash


def _open_leg(
    *,
    symbol: str,
    direction: Direction,
    open_price: float,
    bar_time: pd.Timestamp,
    cash: float,
    config: BacktestConfig,
    reason: str,
) -> tuple[_OpenLeg | None, float]:
    """Open a position sized from cash; returns None if capital insufficient."""
    if cash <= 0.0:
        return None, cash

    entry = fill_price(open_price, direction, config, is_entry=True)
    if entry <= 0.0:
        return None, cash

    size = (cash * config.position_size_pct) / entry
    if size <= 0.0:
        return None, cash

    entry_fee = fee_amount(entry * size, config.fee_rate)
    cost = entry * size + entry_fee
    if cost > cash + 1e-12:
        denom = entry * (1.0 + config.fee_rate)
        if denom <= 0.0:
            return None, cash
        size = cash / denom
        if size <= 0.0:
            return None, cash
        entry_fee = fee_amount(entry * size, config.fee_rate)
        cost = entry * size + entry_fee

    new_cash = cash - cost
    if new_cash < -1e-9:
        return None, cash

    leg = _OpenLeg(
        position=Position(
            symbol=symbol,
            direction=direction,
            entry_price=entry,
            size=size,
            entry_time=bar_time,
        ),
        entry_fee=entry_fee,
        reason=reason,
    )
    return leg, max(0.0, new_cash)


def _resolve_target(signal: Signal) -> Direction:
    if signal.direction is Direction.FLAT or signal.strength == 0.0:
        return Direction.FLAT
    return signal.direction


def run_backtest(
    df: pd.DataFrame,
    signals: list[Signal],
    config: BacktestConfig,
) -> BacktestResult:
    """Iterate bars chronologically; signal at bar t fills on bar t+1 open."""
    if df.empty:
        empty_eq = pd.Series(dtype=float)
        return BacktestResult(
            trades=[],
            equity_curve=empty_eq,
            metrics=_build_metrics(empty_eq, []),
        )

    by_ts = _index_signals(signals)
    cash = float(config.initial_capital)
    leg: _OpenLeg | None = None
    pending: Signal | None = None
    trades: list[Trade] = []
    equity_values: list[float] = []
    timestamps: list[pd.Timestamp] = []

    n = len(df)
    for i in range(n):
        row = df.iloc[i]
        ts = pd.Timestamp(row["timestamp"])
        open_px = float(row["open"])
        close_px = float(row["close"])
        symbol = str(row["symbol"]) if "symbol" in df.columns else "UNKNOWN"

        # 1) Execute pending signal from previous bar at this open.
        if pending is not None:
            target = _resolve_target(pending)
            reason = pending.reason

            if target is Direction.FLAT:
                if leg is not None:
                    exit_px = fill_price(
                        open_px, leg.position.direction, config, is_entry=False
                    )
                    trade, cash = _close_leg(
                        leg,
                        exit_price=exit_px,
                        exit_time=ts,
                        fee_rate=config.fee_rate,
                        reason=reason,
                        cash=cash,
                    )
                    trades.append(trade)
                    leg = None
            elif leg is None:
                new_leg, cash = _open_leg(
                    symbol=symbol,
                    direction=target,
                    open_price=open_px,
                    bar_time=ts,
                    cash=cash,
                    config=config,
                    reason=reason,
                )
                leg = new_leg
            elif leg.position.direction is target:
                pass  # hold
            else:
                # Flip: close then open at same open.
                exit_px = fill_price(
                    open_px, leg.position.direction, config, is_entry=False
                )
                trade, cash = _close_leg(
                    leg,
                    exit_price=exit_px,
                    exit_time=ts,
                    fee_rate=config.fee_rate,
                    reason=reason,
                    cash=cash,
                )
                trades.append(trade)
                leg = None
                new_leg, cash = _open_leg(
                    symbol=symbol,
                    direction=target,
                    open_price=open_px,
                    bar_time=ts,
                    cash=cash,
                    config=config,
                    reason=reason,
                )
                leg = new_leg

            pending = None

        # 2) Queue signal for next bar (ignored on last bar — no t+1).
        sig = by_ts.get(ts)
        if sig is not None and i < n - 1:
            pending = sig

        # 3) Mark equity at close.
        equity_values.append(_mark_equity(cash, leg, close_px))
        timestamps.append(ts)

    # Force-close any remaining position at last bar close.
    if leg is not None:
        last_ts = timestamps[-1]
        last_close = float(df.iloc[-1]["close"])
        exit_px = fill_price(
            last_close, leg.position.direction, config, is_entry=False
        )
        trade, cash = _close_leg(
            leg,
            exit_price=exit_px,
            exit_time=last_ts,
            fee_rate=config.fee_rate,
            reason="end_of_data",
            cash=cash,
        )
        trades.append(trade)
        equity_values[-1] = cash

    equity_curve = pd.Series(
        equity_values, index=pd.DatetimeIndex(timestamps), name="equity"
    )
    return BacktestResult(
        trades=trades,
        equity_curve=equity_curve,
        metrics=_build_metrics(equity_curve, trades),
    )


def _build_metrics(equity: pd.Series, trades: list[Trade]) -> dict[str, float]:
    if len(equity) >= 2:
        returns = equity.pct_change().dropna()
    else:
        returns = pd.Series(dtype=float)
    return {
        "total_return": total_return(equity),
        "sharpe_ratio": sharpe_ratio(returns),
        "max_drawdown": max_drawdown(equity),
        "win_rate": win_rate(trades),
        "profit_factor": profit_factor(trades),
        "n_trades": float(len(trades)),
    }
