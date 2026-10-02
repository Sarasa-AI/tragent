"""Bar-by-bar backtest engine for the 15m architecture.

Execution model
---------------
``timestamp`` is a candle's close time, so a decision taken on bar ``t`` is
filled at the **open of bar ``t+1``**. Nothing in this engine can act on a price
it could not have seen.

Within a bar the resolution order is deliberately pessimistic:

1. **Stop first.** If a bar's low touches the stop and its high touches the
   target, the stop wins. Intrabar path is unknowable from OHLC, and at 15m the
   both-touched case is common enough that an optimistic rule would materially
   inflate results.
2. Then the partial target (``m15_partial_tp`` only, once per trade).
3. Then the trailing stop ratchets, using that bar's close and ATR.
4. Then the hard time stop.

Costs
-----
Fee and slippage are charged on **every** leg, including the partial exit, using
:class:`architectures_15m.costs.CostModel15m`. Slippage is
``(base + atr_frac x ATR%) x multiplier`` — a floor plus a volatility-proportional
term, evaluated at the bar whose price is being filled. Every number this engine
reports is therefore already net; there is no gross figure anywhere.

Sizing
------
Fixed fractional risk: quantity is chosen so that a stop-out costs
``risk_per_trade_frac`` of current equity, before costs. The R multiple of a trade
is its total net P&L divided by ``initial_risk_per_unit * initial_qty``, so
costs, partial fills, and slippage all show up inside R rather than beside it.

One position at a time, long only (spot, no borrow). Re-entry is allowed no
earlier than the bar after the exit bar.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numba import njit

from architectures_15m.costs import CostModel15m
from architectures_15m.features import FeatureBundle15m
from architectures_15m.params import EXIT_PARTIAL_TP, EXIT_TRAIL, ParamSet15m

DEFAULT_INITIAL_EQUITY = 10_000.0

#: Fraction of equity risked per trade. Matches the 4h engine's convention so
#: drawdown percentages are comparable across tracks; it is a sizing choice, not
#: a gate threshold.
DEFAULT_RISK_PER_TRADE_FRAC = 0.01

_MODE_TRAIL = 0
_MODE_PARTIAL_TP = 1

_MODE_CODES = {EXIT_TRAIL: _MODE_TRAIL, EXIT_PARTIAL_TP: _MODE_PARTIAL_TP}

#: Exit reason codes as emitted by the kernel.
REASON_INITIAL_STOP = 0
REASON_TRAIL_STOP = 1
REASON_TIME_STOP = 2
REASON_DATA_END = 3

REASON_NAMES = {
    REASON_INITIAL_STOP: "initial_stop",
    REASON_TRAIL_STOP: "trail_stop",
    REASON_TIME_STOP: "time_stop",
    REASON_DATA_END: "data_end",
}


@njit(cache=True)
def _leg_slippage(atr_pct: float, base: float, atr_frac: float, multiplier: float) -> float:
    volatility = atr_pct if atr_pct == atr_pct and atr_pct > 0.0 else 0.0
    return (base + atr_frac * volatility) * multiplier


@njit(cache=True)
def _run_backtest(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    atr_pct: np.ndarray,
    entries: np.ndarray,
    atr_mult_sl: float,
    atr_mult_trail: float,
    max_hold_bars: int,
    mode_code: int,
    fee_pct: float,
    base_slip: float,
    slip_atr_frac: float,
    slip_mult: float,
    initial_equity: float,
    risk_per_trade_frac: float,
    out_entry_idx: np.ndarray,
    out_exit_idx: np.ndarray,
    out_r: np.ndarray,
    out_pnl: np.ndarray,
    out_equity: np.ndarray,
    out_reason: np.ndarray,
    out_partial: np.ndarray,
    out_bars: np.ndarray,
) -> int:
    n = close.shape[0]
    capacity = out_r.shape[0]
    equity = initial_equity
    count = 0
    i = 0

    while i < n - 1:
        if not entries[i]:
            i += 1
            continue
        if count >= capacity:
            break

        risk_per_unit = atr_mult_sl * atr[i]
        if not (risk_per_unit > 0.0):
            i += 1
            continue

        entry_bar = i + 1
        slip_in = _leg_slippage(atr_pct[i], base_slip, slip_atr_frac, slip_mult)
        fill = open_[entry_bar] * (1.0 + slip_in)
        if not (fill > 0.0):
            i += 1
            continue

        stop = fill - risk_per_unit
        if stop <= 0.0:
            i += 1
            continue

        qty = (equity * risk_per_trade_frac) / risk_per_unit
        if not (qty > 0.0):
            break

        target = fill + risk_per_unit
        remaining = qty
        realized = -(fill * qty * fee_pct)
        highest = high[entry_bar]
        ratcheted = False
        partial_done = False
        exit_bar = -1
        reason = REASON_DATA_END

        j = entry_bar
        while j < n:
            slip_out = _leg_slippage(atr_pct[j], base_slip, slip_atr_frac, slip_mult)

            # 1. Stop first — pessimistic when a bar touches both levels.
            if low[j] <= stop:
                price = stop * (1.0 - slip_out)
                realized += remaining * (price - fill) - price * remaining * fee_pct
                remaining = 0.0
                exit_bar = j
                reason = REASON_TRAIL_STOP if ratcheted else REASON_INITIAL_STOP
                break

            # 2. Partial take-profit at 1R, once, half the original size.
            if mode_code == _MODE_PARTIAL_TP and not partial_done and high[j] >= target:
                half = qty * 0.5
                if half > remaining:
                    half = remaining
                price = target * (1.0 - slip_out)
                realized += half * (price - fill) - price * half * fee_pct
                remaining -= half
                partial_done = True
                # Risk comes off the table: stop to breakeven if not already up.
                if stop < fill:
                    stop = fill
                    ratcheted = True
                if remaining <= 0.0:
                    exit_bar = j
                    reason = REASON_TRAIL_STOP
                    break

            # 3. Chandelier trail, ratchet only.
            if high[j] > highest:
                highest = high[j]
            candidate = highest - atr_mult_trail * atr[j]
            if candidate == candidate and candidate > stop:
                stop = candidate
                ratcheted = True

            # 4. Hard time stop.
            if j - entry_bar + 1 >= max_hold_bars:
                price = close[j] * (1.0 - slip_out)
                realized += remaining * (price - fill) - price * remaining * fee_pct
                remaining = 0.0
                exit_bar = j
                reason = REASON_TIME_STOP
                break

            j += 1

        if remaining > 0.0:
            last = n - 1
            slip_out = _leg_slippage(atr_pct[last], base_slip, slip_atr_frac, slip_mult)
            price = close[last] * (1.0 - slip_out)
            realized += remaining * (price - fill) - price * remaining * fee_pct
            remaining = 0.0
            exit_bar = last
            reason = REASON_DATA_END

        equity += realized
        out_entry_idx[count] = entry_bar
        out_exit_idx[count] = exit_bar
        out_r[count] = realized / (risk_per_unit * qty)
        out_pnl[count] = realized
        out_equity[count] = equity
        out_reason[count] = reason
        out_partial[count] = 1 if partial_done else 0
        out_bars[count] = exit_bar - entry_bar + 1
        count += 1

        if equity <= 0.0:
            break
        i = exit_bar + 1

    return count


@dataclass
class TradeBuffers:
    """Reusable output buffers.

    A five-figure grid evaluates the kernel tens of thousands of times; without
    reuse the allocation churn dominates the run.
    """

    capacity: int
    entry_idx: np.ndarray = field(init=False)
    exit_idx: np.ndarray = field(init=False)
    r: np.ndarray = field(init=False)
    pnl: np.ndarray = field(init=False)
    equity: np.ndarray = field(init=False)
    reason: np.ndarray = field(init=False)
    partial: np.ndarray = field(init=False)
    bars: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        size = max(int(self.capacity), 1)
        self.capacity = size
        self.entry_idx = np.zeros(size, dtype=np.int64)
        self.exit_idx = np.zeros(size, dtype=np.int64)
        self.r = np.zeros(size, dtype=np.float64)
        self.pnl = np.zeros(size, dtype=np.float64)
        self.equity = np.zeros(size, dtype=np.float64)
        self.reason = np.zeros(size, dtype=np.int64)
        self.partial = np.zeros(size, dtype=np.int64)
        self.bars = np.zeros(size, dtype=np.int64)

    def ensure(self, needed: int) -> None:
        if needed > self.capacity:
            self.capacity = int(needed)
            self.__post_init__()


@dataclass(frozen=True)
class TradeLedger:
    """Closed trades from one simulation, in chronological order."""

    entry_idx: np.ndarray
    exit_idx: np.ndarray
    r: np.ndarray
    pnl: np.ndarray
    equity: np.ndarray
    reason: np.ndarray
    partial: np.ndarray
    bars: np.ndarray
    initial_equity: float
    n_bars: int

    @property
    def n_trades(self) -> int:
        return int(self.r.shape[0])

    def equity_curve(self) -> np.ndarray:
        """Equity after each closed trade, prefixed with the starting value."""
        return np.concatenate(([self.initial_equity], self.equity))

    def to_frame(self, timestamps: pd.Series | None = None) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "entry_idx": self.entry_idx,
                "exit_idx": self.exit_idx,
                "r_multiple": self.r,
                "net_pnl": self.pnl,
                "equity_after": self.equity,
                "bars_held": self.bars,
                "partial_hit": self.partial.astype(bool),
                "exit_reason": [REASON_NAMES[int(code)] for code in self.reason],
            }
        )
        if timestamps is not None:
            stamps = pd.to_datetime(timestamps, utc=True).to_numpy()
            frame["entry_time"] = stamps[self.entry_idx]
            frame["exit_time"] = stamps[self.exit_idx]
        return frame


def simulate(
    df: pd.DataFrame,
    bundle: FeatureBundle15m,
    params: ParamSet15m,
    entries: np.ndarray,
    costs: CostModel15m,
    *,
    initial_equity: float = DEFAULT_INITIAL_EQUITY,
    risk_per_trade_frac: float = DEFAULT_RISK_PER_TRADE_FRAC,
    buffers: TradeBuffers | None = None,
) -> TradeLedger:
    """Run the bar walk and return the closed-trade ledger."""
    n = len(df)
    if entries.shape[0] != n:
        raise ValueError(f"entries length {entries.shape[0]} != frame length {n}")
    if len(bundle) != n:
        raise ValueError(f"feature bundle length {len(bundle)} != frame length {n}")
    return simulate_arrays(
        df["open"].to_numpy(dtype=np.float64),
        df["high"].to_numpy(dtype=np.float64),
        df["low"].to_numpy(dtype=np.float64),
        df["close"].to_numpy(dtype=np.float64),
        bundle.atr,
        bundle.atr_pct,
        np.ascontiguousarray(entries, dtype=np.bool_),
        params,
        costs,
        initial_equity=initial_equity,
        risk_per_trade_frac=risk_per_trade_frac,
        buffers=buffers,
    )


def simulate_arrays(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    atr_pct: np.ndarray,
    entries: np.ndarray,
    params: ParamSet15m,
    costs: CostModel15m,
    *,
    initial_equity: float = DEFAULT_INITIAL_EQUITY,
    risk_per_trade_frac: float = DEFAULT_RISK_PER_TRADE_FRAC,
    buffers: TradeBuffers | None = None,
) -> TradeLedger:
    """Array-level entry point — takes views, copies nothing.

    The WFO calls this tens of thousands of times on slices of one cached frame,
    so it deliberately accepts raw arrays: rebuilding a DataFrame slice per call
    would spend more time in ``memcpy`` than in the backtest itself.

    NaNs in ``atr`` / ``atr_pct`` need no cleaning. A NaN risk unit fails
    ``risk_per_unit > 0.0`` so the entry is skipped, and a NaN trail candidate
    fails its own self-comparison so the stop does not move. Both are the correct
    behaviour for "not yet observable".
    """
    n = close.shape[0]
    if entries.shape[0] != n:
        raise ValueError(f"entries length {entries.shape[0]} != bar count {n}")

    # An entry needs one bar to fill and one to exit, so trades can never exceed
    # half the bar count.
    capacity = max(n // 2 + 1, 16)
    if buffers is None:
        buffers = TradeBuffers(capacity)
    else:
        buffers.ensure(capacity)

    count = _run_backtest(
        open_,
        high,
        low,
        close,
        atr,
        atr_pct,
        entries,
        float(params.atr_mult_sl),
        float(params.atr_mult_trail),
        int(params.max_hold_bars),
        _MODE_CODES[params.exit_mode],
        float(costs.fee_pct),
        float(costs.base_slippage_pct),
        float(costs.slippage_atr_frac),
        float(costs.slippage_multiplier),
        float(initial_equity),
        float(risk_per_trade_frac),
        buffers.entry_idx,
        buffers.exit_idx,
        buffers.r,
        buffers.pnl,
        buffers.equity,
        buffers.reason,
        buffers.partial,
        buffers.bars,
    )

    return TradeLedger(
        entry_idx=buffers.entry_idx[:count].copy(),
        exit_idx=buffers.exit_idx[:count].copy(),
        r=buffers.r[:count].copy(),
        pnl=buffers.pnl[:count].copy(),
        equity=buffers.equity[:count].copy(),
        reason=buffers.reason[:count].copy(),
        partial=buffers.partial[:count].copy(),
        bars=buffers.bars[:count].copy(),
        initial_equity=float(initial_equity),
        n_bars=n,
    )


_WARMED_UP = False


def warmup_numba_15m() -> None:
    """Force JIT compilation of this package's kernels in the current process.

    Concurrent first-touch compilation across ``ProcessPoolExecutor`` workers can
    deadlock or peg CPUs on Numba spinlocks — on macOS/spawn especially, since
    children do not inherit the parent's compiled code. Call this in the main
    process before spawning, and in each worker initializer. Idempotent.
    """
    global _WARMED_UP
    if _WARMED_UP:
        return

    from architectures_15m.features import (
        _entry_mask_kernel,
        _rolling_rank_kernel,
        _run_length,
    )

    _run_length(np.zeros(4, dtype=np.bool_))
    _rolling_rank_kernel(
        np.zeros(4, dtype=np.int64), np.ones(4, dtype=np.bool_), 2, 1
    )
    _leg_slippage(0.01, 0.0008, 0.05, 1.0)

    size = 8
    ramp = np.linspace(100.0, 110.0, size)
    _entry_mask_kernel(
        ramp,
        ramp * 0.99,
        np.full(size, 1.0),
        np.full(size, 0.01),
        np.full(size, 0.5),
        np.ones(size, dtype=np.bool_),
        np.zeros(size, dtype=np.int64),
        np.ones(24, dtype=np.bool_),
        0.0,
        1.0,
        2.0,
        3.0,
        1,
        0.00075,
        0.0008,
        0.05,
        1.0,
        0,
        np.zeros(size, dtype=np.bool_),
    )

    buffers = TradeBuffers(4)
    for mode in (_MODE_TRAIL, _MODE_PARTIAL_TP):
        _run_backtest(
            ramp,
            ramp * 1.01,
            ramp * 0.99,
            ramp,
            np.full(size, 1.0),
            np.full(size, 0.01),
            np.ones(size, dtype=np.bool_),
            2.0,
            2.0,
            4,
            mode,
            0.00075,
            0.0008,
            0.05,
            1.0,
            10_000.0,
            0.01,
            buffers.entry_idx,
            buffers.exit_idx,
            buffers.r,
            buffers.pnl,
            buffers.equity,
            buffers.reason,
            buffers.partial,
            buffers.bars,
        )
    _WARMED_UP = True


__all__ = [
    "DEFAULT_INITIAL_EQUITY",
    "DEFAULT_RISK_PER_TRADE_FRAC",
    "REASON_DATA_END",
    "REASON_INITIAL_STOP",
    "REASON_NAMES",
    "REASON_TIME_STOP",
    "REASON_TRAIL_STOP",
    "TradeBuffers",
    "TradeLedger",
    "simulate",
    "simulate_arrays",
    "warmup_numba_15m",
]
