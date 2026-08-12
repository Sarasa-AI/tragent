"""Execution circuit breakers: stale feed, slippage, rate limits, bar sanity."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from engine.risk.config import RiskConfig
from engine.risk.engine import RiskAction, RiskVerdict, is_entry_signal
from engine.risk.state import RiskState, RiskStatus
from engine.signals.types import Signal


class CircuitBreaker:
    """Execution-level guards evaluated before queueing a signal."""

    def __init__(
        self,
        config: RiskConfig,
        *,
        now_fn: Callable[[], pd.Timestamp] | None = None,
    ) -> None:
        self.config = config
        self.now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))

    def check_stale_feed(
        self,
        bar: dict[str, Any],
        *,
        now: pd.Timestamp | None = None,
    ) -> RiskVerdict | None:
        cfg = self.config
        if cfg.max_feed_staleness_sec is None:
            return None

        wall = pd.Timestamp(now) if now is not None else pd.Timestamp(self.now_fn())
        if wall.tzinfo is None:
            wall = wall.tz_localize("UTC")
        else:
            wall = wall.tz_convert("UTC")

        bar_ts = pd.Timestamp(bar["timestamp"])
        if bar_ts.tzinfo is None:
            bar_ts = bar_ts.tz_localize("UTC")
        else:
            bar_ts = bar_ts.tz_convert("UTC")

        lag_sec = (wall - bar_ts).total_seconds()
        if lag_sec > cfg.max_feed_staleness_sec:
            return RiskVerdict(
                RiskAction.BLOCK,
                f"stale_feed:{lag_sec:.1f}s>{cfg.max_feed_staleness_sec}s",
            )
        return None

    def check_slippage(
        self,
        signal: Signal | None,
        bar: dict[str, Any],
        *,
        signal_price: float | None = None,
    ) -> RiskVerdict | None:
        """Reject entries when mark (bar close) diverges from signal price."""
        cfg = self.config
        if cfg.max_slippage_pct is None:
            return None
        if not is_entry_signal(signal):
            return None

        mark = float(bar["close"])
        ref = float(signal_price) if signal_price is not None else mark
        # Prefer indicator snapshot signal_price if present.
        if signal is not None and "signal_price" in signal.indicator_snapshot:
            ref = float(signal.indicator_snapshot["signal_price"])
        if ref <= 0:
            return None

        deviation_pct = abs(mark - ref) / ref * 100.0
        if deviation_pct > cfg.max_slippage_pct:
            return RiskVerdict(
                RiskAction.BLOCK,
                f"max_slippage:{deviation_pct:.4f}%>{cfg.max_slippage_pct}%",
            )
        return None

    def check_order_rate(
        self,
        state: RiskState,
        signal: Signal | None,
        *,
        now: pd.Timestamp,
    ) -> RiskVerdict | None:
        """Trip HALTED if too many non-None signals are queued in the window."""
        cfg = self.config
        if cfg.max_orders_per_window is None:
            return None
        if signal is None:
            return None

        now_ts = pd.Timestamp(now)
        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize("UTC")
        epoch = now_ts.timestamp()
        window = float(cfg.order_rate_window_sec)

        # Prune old timestamps.
        state.recent_order_timestamps = [
            t for t in state.recent_order_timestamps if epoch - t <= window
        ]
        # Tentatively count this order.
        count = len(state.recent_order_timestamps) + 1
        if count > cfg.max_orders_per_window:
            state.status = RiskStatus.HALTED
            state.halt_reason = (
                f"order_rate:{count}>{cfg.max_orders_per_window}"
                f"/{int(window)}s"
            )
            return RiskVerdict(RiskAction.FLATTEN, state.halt_reason)

        state.recent_order_timestamps.append(epoch)
        return None

    def check_bar_sanity(
        self,
        bar: dict[str, Any],
        *,
        recent_ranges: list[float] | None = None,
    ) -> RiskVerdict | None:
        """Reject bars with NaN / non-positive prices or absurd ranges."""
        for key in ("open", "high", "low", "close"):
            val = bar.get(key)
            try:
                px = float(val)
            except (TypeError, ValueError):
                return RiskVerdict(RiskAction.BLOCK, f"bar_sanity:invalid_{key}")
            if px != px or px <= 0:  # NaN or non-positive
                return RiskVerdict(RiskAction.BLOCK, f"bar_sanity:bad_{key}")

        high = float(bar["high"])
        low = float(bar["low"])
        if high < low:
            return RiskVerdict(RiskAction.BLOCK, "bar_sanity:high<low")

        cfg = self.config
        if cfg.max_bar_range_mult is not None and recent_ranges:
            avg_range = sum(recent_ranges) / len(recent_ranges)
            if avg_range > 0:
                bar_range = high - low
                if bar_range > avg_range * cfg.max_bar_range_mult:
                    return RiskVerdict(
                        RiskAction.BLOCK,
                        (
                            f"bar_sanity:range:{bar_range:.4f}"
                            f">{avg_range * cfg.max_bar_range_mult:.4f}"
                        ),
                    )
        return None

    def check_equity_floor(
        self,
        state: RiskState,
        *,
        equity: float,
    ) -> RiskVerdict | None:
        """Hard halt when total drawdown from initial equity exceeds limit."""
        cfg = self.config
        if cfg.max_total_drawdown_pct is None:
            return None
        if state.initial_equity is None or state.initial_equity <= 0:
            return None

        dd_pct = (
            (state.initial_equity - equity) / state.initial_equity
        ) * 100.0
        if dd_pct >= cfg.max_total_drawdown_pct:
            state.status = RiskStatus.HALTED
            state.halt_reason = (
                f"equity_floor:{dd_pct:.2f}%>={cfg.max_total_drawdown_pct}%"
            )
            return RiskVerdict(RiskAction.FLATTEN, state.halt_reason)
        return None
