"""Paper trading broker with backtest-parity fills and JSON persistence."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from engine.backtest.execution import fee_amount, fill_price
from engine.backtest.types import Position, Trade
from engine.config import BacktestConfig
from engine.runner.notifier import BaseNotifier
from engine.signals.types import Direction, Signal


@dataclass
class _OpenLeg:
    position: Position
    entry_fee: float
    reason: str


def _gross_pnl(direction: Direction, entry: float, exit_: float, size: float) -> float:
    if direction is Direction.LONG:
        return (exit_ - entry) * size
    return (entry - exit_) * size


def _resolve_target(signal: Signal) -> Direction:
    if signal.direction is Direction.FLAT or signal.strength == 0.0:
        return Direction.FLAT
    return signal.direction


def _ts_to_iso(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).isoformat()


def _ts_from_iso(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _signal_to_dict(signal: Signal) -> dict[str, Any]:
    return {
        "timestamp": _ts_to_iso(signal.timestamp),
        "symbol": signal.symbol,
        "timeframe": signal.timeframe,
        "direction": signal.direction.value,
        "strength": signal.strength,
        "reason": signal.reason,
        "indicator_snapshot": dict(signal.indicator_snapshot),
    }


def _signal_from_dict(data: dict[str, Any]) -> Signal:
    return Signal(
        timestamp=_ts_from_iso(str(data["timestamp"])),
        symbol=str(data["symbol"]),
        timeframe=str(data["timeframe"]),
        direction=Direction(str(data["direction"])),
        strength=float(data["strength"]),
        reason=str(data["reason"]),
        indicator_snapshot={str(k): float(v) for k, v in data.get("indicator_snapshot", {}).items()},
    )


def _position_to_dict(pos: Position) -> dict[str, Any]:
    return {
        "symbol": pos.symbol,
        "direction": pos.direction.value,
        "entry_price": pos.entry_price,
        "size": pos.size,
        "entry_time": _ts_to_iso(pos.entry_time),
    }


def _position_from_dict(data: dict[str, Any]) -> Position:
    return Position(
        symbol=str(data["symbol"]),
        direction=Direction(str(data["direction"])),
        entry_price=float(data["entry_price"]),
        size=float(data["size"]),
        entry_time=_ts_from_iso(str(data["entry_time"])),
    )


def _trade_to_dict(trade: Trade) -> dict[str, Any]:
    return {
        "entry_time": _ts_to_iso(trade.entry_time),
        "exit_time": _ts_to_iso(trade.exit_time),
        "symbol": trade.symbol,
        "direction": trade.direction.value,
        "entry_price": trade.entry_price,
        "exit_price": trade.exit_price,
        "size": trade.size,
        "pnl": trade.pnl,
        "net_pnl": trade.net_pnl,
        "fee": trade.fee,
        "reason": trade.reason,
    }


def _trade_from_dict(data: dict[str, Any]) -> Trade:
    return Trade(
        entry_time=_ts_from_iso(str(data["entry_time"])),
        exit_time=_ts_from_iso(str(data["exit_time"])),
        symbol=str(data["symbol"]),
        direction=Direction(str(data["direction"])),
        entry_price=float(data["entry_price"]),
        exit_price=float(data["exit_price"]),
        size=float(data["size"]),
        pnl=float(data["pnl"]),
        net_pnl=float(data["net_pnl"]),
        fee=float(data["fee"]),
        reason=str(data["reason"]),
    )


class PaperBroker:
    """Paper broker mirroring backtest cash / position / fee accounting."""

    def __init__(
        self,
        config: BacktestConfig,
        state_path: str | Path,
        *,
        load_existing: bool = True,
        notifier: BaseNotifier | None = None,
    ) -> None:
        self.config = config
        self.state_path = Path(state_path)
        self.notifier = notifier
        self.cash = float(config.initial_capital)
        self._leg: _OpenLeg | None = None
        self.pending: Signal | None = None
        self.trades: list[Trade] = []
        self.symbol: str | None = None
        self.timeframe: str | None = None

        if load_existing and self.state_path.exists():
            self.load()

    @property
    def position(self) -> Position | None:
        return None if self._leg is None else self._leg.position

    def queue_signal(self, signal: Signal | None) -> None:
        """Queue a signal to fill on the next bar open."""
        self.pending = signal
        self.save()

    def on_bar_open(
        self,
        symbol: str,
        open_price: float,
        bar_time: pd.Timestamp,
    ) -> list[Trade]:
        """Execute any pending signal at this bar's open. Returns newly closed trades."""
        self.symbol = symbol
        if self.pending is None:
            return []

        pending = self.pending
        self.pending = None
        target = _resolve_target(pending)
        reason = pending.reason
        closed: list[Trade] = []
        config = self.config

        opened = False
        if target is Direction.FLAT:
            if self._leg is not None:
                exit_px = fill_price(
                    open_price, self._leg.position.direction, config, is_entry=False
                )
                trade, self.cash = self._close_leg(
                    self._leg,
                    exit_price=exit_px,
                    exit_time=bar_time,
                    reason=reason,
                )
                self.trades.append(trade)
                closed.append(trade)
                self._leg = None
        elif self._leg is None:
            self._leg, self.cash = self._open_leg(
                symbol=symbol,
                direction=target,
                open_price=open_price,
                bar_time=bar_time,
                reason=reason,
            )
            opened = self._leg is not None
        elif self._leg.position.direction is target:
            pass  # hold
        else:
            exit_px = fill_price(
                open_price, self._leg.position.direction, config, is_entry=False
            )
            trade, self.cash = self._close_leg(
                self._leg,
                exit_price=exit_px,
                exit_time=bar_time,
                reason=reason,
            )
            self.trades.append(trade)
            closed.append(trade)
            self._leg = None
            self._leg, self.cash = self._open_leg(
                symbol=symbol,
                direction=target,
                open_price=open_price,
                bar_time=bar_time,
                reason=reason,
            )
            opened = self._leg is not None

        for trade in closed:
            self._notify_trade(trade, symbol)
        if opened and self._leg is not None:
            self._notify_entry(self._leg, symbol)

        self.save()
        return closed

    def _notify_trade(self, trade: Trade, symbol: str) -> None:
        if self.notifier is None:
            return
        try:
            self.notifier.notify_trade(trade, symbol)
        except Exception:
            # Never let notification failures halt paper trading.
            pass

    def _notify_entry(self, leg: _OpenLeg, symbol: str) -> None:
        if self.notifier is None:
            return
        pos = leg.position
        side = pos.direction.value.upper()
        message = (
            f"🟢 Trade Opened | Symbol: {symbol} | Side: {side} | "
            f"Entry Price: {pos.entry_price} | Size: {pos.size}"
        )
        try:
            self.notifier.notify_message(message)
        except Exception:
            # Never let notification failures halt paper trading.
            pass

    def status(self) -> dict[str, Any]:
        pos = self.position
        return {
            "cash": self.cash,
            "position": None if pos is None else _position_to_dict(pos),
            "entry_fee": None if self._leg is None else self._leg.entry_fee,
            "pending": None if self.pending is None else _signal_to_dict(self.pending),
            "n_trades": len(self.trades),
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "state_path": str(self.state_path),
        }

    def send_status_report(self, *, mark_price: float | None = None) -> dict[str, Any]:
        """Compile status (cash, position, PnL, trades) and optionally notify."""
        data = dict(self.status())
        unrealized: float | None = None
        equity = float(self.cash)

        if self._leg is not None and mark_price is not None:
            pos = self._leg.position
            unrealized = _gross_pnl(pos.direction, pos.entry_price, mark_price, pos.size)
            exit_fee_est = fee_amount(mark_price * pos.size, self.config.fee_rate)
            entry_notional = pos.entry_price * pos.size
            equity = self.cash + entry_notional + unrealized - exit_fee_est

        curve: list[float] = []
        cumulative = 0.0
        for trade in self.trades:
            cumulative += float(trade.net_pnl)
            curve.append(cumulative)
        if self._leg is not None and mark_price is not None:
            curve.append(equity)
        elif not curve:
            curve.append(equity)

        data["unrealized_pnl"] = unrealized
        data["equity"] = equity
        data["equity_curve"] = curve
        data["mark_price"] = mark_price

        symbol = self.symbol or (data.get("symbol") or "")
        if self.notifier is not None:
            try:
                self.notifier.notify_status_report(data, str(symbol))
            except Exception:
                pass
        return data

    def save(self) -> None:
        """Atomically persist broker state to JSON."""
        payload: dict[str, Any] = {
            "cash": self.cash,
            "position": None if self._leg is None else _position_to_dict(self._leg.position),
            "entry_fee": None if self._leg is None else self._leg.entry_fee,
            "entry_reason": None if self._leg is None else self._leg.reason,
            "pending": None if self.pending is None else _signal_to_dict(self.pending),
            "trades": [_trade_to_dict(t) for t in self.trades],
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "updated_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "config": {
                "initial_capital": self.config.initial_capital,
                "fee_rate": self.config.fee_rate,
                "slippage": self.config.slippage,
                "position_size_pct": self.config.position_size_pct,
                "execution_price": self.config.execution_price,
            },
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.state_path.name}.",
            suffix=".tmp",
            dir=str(self.state_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp_name, self.state_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def load(self) -> None:
        """Restore state from ``state_path``."""
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.cash = float(raw["cash"])
        self.symbol = raw.get("symbol")
        self.timeframe = raw.get("timeframe")

        pos_data = raw.get("position")
        if pos_data is None:
            self._leg = None
        else:
            self._leg = _OpenLeg(
                position=_position_from_dict(pos_data),
                entry_fee=float(raw.get("entry_fee") or 0.0),
                reason=str(raw.get("entry_reason") or ""),
            )

        pending_data = raw.get("pending")
        self.pending = None if pending_data is None else _signal_from_dict(pending_data)
        self.trades = [_trade_from_dict(t) for t in raw.get("trades", [])]

    def _open_leg(
        self,
        *,
        symbol: str,
        direction: Direction,
        open_price: float,
        bar_time: pd.Timestamp,
        reason: str,
    ) -> tuple[_OpenLeg | None, float]:
        cash = self.cash
        config = self.config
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

    def _close_leg(
        self,
        leg: _OpenLeg,
        *,
        exit_price: float,
        exit_time: pd.Timestamp,
        reason: str,
    ) -> tuple[Trade, float]:
        pos = leg.position
        exit_fee = fee_amount(exit_price * pos.size, self.config.fee_rate)
        total_fee = leg.entry_fee + exit_fee
        pnl = _gross_pnl(pos.direction, pos.entry_price, exit_price, pos.size)
        net_pnl = pnl - total_fee
        entry_notional = pos.entry_price * pos.size
        new_cash = self.cash + entry_notional + pnl - exit_fee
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
