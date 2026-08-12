"""Paper trading event loop: closed bars → signals → next-open fills."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import pandas as pd

from engine.backtest.execution import fee_amount
from engine.config import BacktestConfig, StrategyConfig
from engine.runner.broker import PaperBroker
from engine.runner.feed import CandleFeed, normalize_bar
from engine.signals.types import Direction, Signal
from engine.signals.window import RollingWindow
from engine.strategy import generate_strategy_signals, strategy_required_window_size

if TYPE_CHECKING:
    from engine.risk.manager import RiskManager


def _signal_for_timestamp(signals: list[Signal], ts: pd.Timestamp) -> Signal | None:
    """Last signal at ``ts`` wins (matches backtest indexing)."""
    target = pd.Timestamp(ts)
    chosen: Signal | None = None
    for signal in signals:
        if pd.Timestamp(signal.timestamp) == target:
            chosen = signal
    return chosen


def _mark_equity(broker: PaperBroker, mark_price: float) -> float:
    """Mark-to-market equity (mirrors PaperBroker.send_status_report math)."""
    equity = float(broker.cash)
    leg = broker._leg  # noqa: SLF001 — shared accounting with status report
    if leg is not None:
        pos = leg.position
        if pos.direction is Direction.LONG:
            unrealized = (mark_price - pos.entry_price) * pos.size
        else:
            unrealized = (pos.entry_price - mark_price) * pos.size
        exit_fee_est = fee_amount(mark_price * pos.size, broker.config.fee_rate)
        entry_notional = pos.entry_price * pos.size
        equity = broker.cash + entry_notional + unrealized - exit_fee_est
    return equity


def run_paper_trading(
    symbol: str,
    timeframe: str,
    strategy_config: StrategyConfig,
    backtest_config: BacktestConfig,
    *,
    feed: CandleFeed,
    broker: PaperBroker,
    history: pd.DataFrame | None = None,
    max_bars: int | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    poll_interval_sec: float | None = None,
    market_type: str = "crypto",
    status_report_every_n_bars: int | None = None,
    risk_manager: RiskManager | None = None,
) -> PaperBroker:
    """Run the paper trading loop until ``max_bars`` new closes (or forever).

    On each newly closed candle:
      1. Execute any pending signal at this bar's open.
      2. Append bar to the sliding window.
      3. Evaluate ``generate_strategy_signals`` and queue the bar's signal.
      4. When ``risk_manager`` is set, filter / flatten the queued signal.
    """
    _ = backtest_config  # broker already carries execution config
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    interval = (
        poll_interval_sec
        if poll_interval_sec is not None
        else float(getattr(feed, "poll_interval_sec", 1.0))
    )

    window = RollingWindow(max_bars=strategy_required_window_size(strategy_config))
    broker.symbol = symbol
    broker.timeframe = timeframe

    if history is not None and not history.empty:
        for _, row in history.iterrows():
            window.append(
                normalize_bar(
                    row,
                    symbol=symbol,
                    timeframe=timeframe,
                    market_type=market_type,
                )
            )

    processed = 0
    idle_rounds = 0
    try:
        while max_bars is None or processed < max_bars:
            batch = feed.poll()
            if not batch:
                idle_rounds += 1
                # Finite mock feeds: stop after a few empty polls.
                if max_bars is not None and idle_rounds >= 2:
                    break
                if max_bars is None:
                    sleeper(interval)
                continue

            idle_rounds = 0
            for bar in batch:
                if max_bars is not None and processed >= max_bars:
                    break

                ts = pd.Timestamp(bar["timestamp"])
                open_px = float(bar["open"])
                close_px = float(bar["close"])
                bar_symbol = str(bar.get("symbol", symbol))

                # 1) Fill pending from previous close at this open.
                closed = broker.on_bar_open(bar_symbol, open_px, ts)

                # 2) Append closed bar and evaluate strategy.
                window.append(bar)
                signals = generate_strategy_signals(window.df, strategy_config)
                signal = _signal_for_timestamp(signals, ts)

                # 3) Optional risk gate between strategy and queue.
                if risk_manager is not None:
                    from engine.risk.engine import RiskAction

                    equity = _mark_equity(broker, close_px)
                    risk_manager.on_fills(closed, equity=equity, now=ts)
                    decision = risk_manager.evaluate(
                        signal,
                        bar,
                        cash=float(broker.cash),
                        position_size_pct=float(broker.config.position_size_pct),
                        equity=equity,
                        initial_capital=float(broker.config.initial_capital),
                        signal_price=close_px,
                        now=ts,
                        broker_status=broker.status(),
                    )
                    if decision.action is RiskAction.FLATTEN:
                        signal = decision.signal
                    elif decision.action is RiskAction.BLOCK:
                        signal = None
                    else:
                        signal = decision.signal

                # 4) Queue for next open (always queue; None clears pending).
                broker.queue_signal(signal)

                processed += 1
                if (
                    status_report_every_n_bars is not None
                    and status_report_every_n_bars > 0
                    and processed % status_report_every_n_bars == 0
                ):
                    broker.send_status_report(mark_price=close_px)
    finally:
        close_fn = getattr(feed, "close", None)
        if callable(close_fn):
            close_fn()
        broker.save()

    return broker


def bootstrap_history_from_feed(
    feed: CandleFeed,
    *,
    max_bars: int,
) -> pd.DataFrame:
    """Collect up to ``max_bars`` closed bars from a single poll (warm start)."""
    bars = feed.poll()
    if not bars:
        return pd.DataFrame()
    # Keep the most recent max_bars without treating them as "new" live events —
    # caller should seed the window; feed's last_emitted already advanced.
    return pd.DataFrame(bars[-max_bars:])
