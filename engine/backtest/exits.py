"""Pure exit-price helpers for ATR backtester exit modes.

Assumptions
-----------
- Chandelier / post-partial trail ATR is the **prior closed bar's ATR**
  (``ATR[i-1]`` on bar ``i``). Same-bar ATR is not known at bar open.
- ``sl_atr_mult`` defines position sizing and (for ``partial_tp`` pre-1R) the
  initial hard stop distance.
- Chandelier mode has no fixed take-profit; the trailing formula applies from
  the entry bar onward.
- Partial TP closes 50% at RR = 1.0, then moves the remainder to breakeven and
  trails with chandelier logic.
- Same-bar high/low may still ratchet extremes and trigger stop hits
  (standard intrabar simulation).
"""

from __future__ import annotations

import numpy as np
from numba import njit

# Reason codes returned by ``calculate_chandelier_exit``.
EXIT_NONE = 0
EXIT_STOP = 1
EXIT_SIGNAL = 2


def chandelier_stop_long(
    highest_high: float,
    atr: float,
    mult: float,
    floor: float,
) -> float:
    """Long trailing stop: max(floor, highest_high - mult * ATR)."""
    return max(floor, highest_high - mult * atr)


def chandelier_stop_short(
    lowest_low: float,
    atr: float,
    mult: float,
    ceiling: float,
) -> float:
    """Short trailing stop: min(ceiling, lowest_low + mult * ATR)."""
    return min(ceiling, lowest_low + mult * atr)


def partial_tp_price_long(entry: float, stop_distance: float) -> float:
    """Long partial take-profit at RR = 1.0."""
    return entry + stop_distance


def partial_tp_price_short(entry: float, stop_distance: float) -> float:
    """Short partial take-profit at RR = 1.0."""
    return entry - stop_distance


def aggregate_r_multiple(
    total_pnl: float,
    stop_distance: float,
    initial_size: float,
) -> float:
    """R-multiple using original risk unit (stop_distance * initial_size)."""
    risk_unit = stop_distance * initial_size
    if risk_unit == 0.0:
        return 0.0
    return total_pnl / risk_unit


@njit
def calculate_chandelier_exit(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atrs: np.ndarray,
    entries: np.ndarray,
    signal_exits: np.ndarray,
    is_long: bool,
    multiplier: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Path-dependent chandelier trail; Numba kernel (1D arrays only).

    Parameters
    ----------
    highs, lows, closes, atrs:
        Bar OHLC and ATR as ``float64`` 1D arrays (same length). Trail math
        on bar ``i`` uses ``atrs[i-1]`` (lagged); bar ``0`` has no prior ATR.
    entries:
        Fill-time entry candidates (``bool_``). True means enter at this bar
        if currently flat.
    signal_exits:
        Fill-time signal-exit candidates (``bool_``). Checked at bar open
        before trail update (matches next-open engine order).
    is_long:
        True for long trail; False for short.
    multiplier:
        ATR multiple for the trailing stop.

    Returns
    -------
    exits : bool_ array
        True on bars where the position is closed.
    exit_prices : float64 array
        Stop price on ``EXIT_STOP`` bars; NaN otherwise (signal exits use
        open fill in Python accounting).
    reasons : int64 array
        ``EXIT_NONE`` / ``EXIT_STOP`` / ``EXIT_SIGNAL``.
    """
    n = len(closes)
    exits = np.zeros(n, dtype=np.bool_)
    exit_prices = np.empty(n, dtype=np.float64)
    reasons = np.zeros(n, dtype=np.int64)
    for i in range(n):
        exit_prices[i] = np.nan

    in_position = False
    highest_high = 0.0
    lowest_low = 0.0
    trailing_stop = 0.0

    for i in range(n):
        # Lag: trail uses prior closed ATR (known at bar open), not ATR[i].
        if i > 0:
            atr = atrs[i - 1]
        else:
            atr = np.nan
        atr_ok = atr == atr and atr > 0.0  # NaN-safe

        if not in_position:
            if entries[i]:
                in_position = True
                if is_long:
                    highest_high = highs[i]
                    if atr_ok:
                        trailing_stop = highest_high - (atr * multiplier)
                    else:
                        trailing_stop = -1.0e300
                else:
                    lowest_low = lows[i]
                    if atr_ok:
                        trailing_stop = lowest_low + (atr * multiplier)
                    else:
                        trailing_stop = 1.0e300
                # Entry bar: update trail extremes and allow same-bar stop
                # (matches atr_engine open → _update_trailing → exit check).
                if is_long:
                    if highs[i] > highest_high:
                        highest_high = highs[i]
                    if atr_ok:
                        new_stop = highest_high - (atr * multiplier)
                        if new_stop > trailing_stop:
                            trailing_stop = new_stop
                    if lows[i] <= trailing_stop:
                        exits[i] = True
                        exit_prices[i] = trailing_stop
                        reasons[i] = EXIT_STOP
                        in_position = False
                else:
                    if lows[i] < lowest_low:
                        lowest_low = lows[i]
                    if atr_ok:
                        new_stop = lowest_low + (atr * multiplier)
                        if new_stop < trailing_stop:
                            trailing_stop = new_stop
                    if highs[i] >= trailing_stop:
                        exits[i] = True
                        exit_prices[i] = trailing_stop
                        reasons[i] = EXIT_STOP
                        in_position = False
            continue

        # In position: signal exit at open beats intrabar stop.
        if signal_exits[i]:
            exits[i] = True
            reasons[i] = EXIT_SIGNAL
            in_position = False
            continue

        if is_long:
            if highs[i] > highest_high:
                highest_high = highs[i]
            if atr_ok:
                new_stop = highest_high - (atr * multiplier)
                if new_stop > trailing_stop:
                    trailing_stop = new_stop
            if lows[i] <= trailing_stop:
                exits[i] = True
                exit_prices[i] = trailing_stop
                reasons[i] = EXIT_STOP
                in_position = False
        else:
            if lows[i] < lowest_low:
                lowest_low = lows[i]
            if atr_ok:
                new_stop = lowest_low + (atr * multiplier)
                if new_stop < trailing_stop:
                    trailing_stop = new_stop
            if highs[i] >= trailing_stop:
                exits[i] = True
                exit_prices[i] = trailing_stop
                reasons[i] = EXIT_STOP
                in_position = False

    return exits, exit_prices, reasons


def _warmup_chandelier_exit() -> None:
    """Compile both ``is_long`` specializations of the chandelier kernel."""
    n = 2
    highs = np.zeros(n, dtype=np.float64)
    lows = np.zeros(n, dtype=np.float64)
    closes = np.zeros(n, dtype=np.float64)
    atrs = np.ones(n, dtype=np.float64)
    entries = np.zeros(n, dtype=np.bool_)
    signal_exits = np.zeros(n, dtype=np.bool_)
    calculate_chandelier_exit(
        highs, lows, closes, atrs, entries, signal_exits, True, 2.0
    )
    calculate_chandelier_exit(
        highs, lows, closes, atrs, entries, signal_exits, False, 2.0
    )


# Registry of warm-up callables, one per @njit kernel (and per type
# specialization). ANY new @njit function reachable from the WFO eval path
# MUST be added here so it is compiled before process pools spawn.
# As of now `calculate_chandelier_exit` is the only Numba kernel in the
# project; ATR/Donchian/EMA/ADX indicators are pandas/NumPy/TA-Lib and do
# not JIT-compile.
_NUMBA_WARMUPS: tuple = (_warmup_chandelier_exit,)

_WARMED_UP = False


def warmup_numba_compilers() -> None:
    """Force JIT compilation of ALL registered Numba kernels in this process.

    Call from the main process before spawning ``ProcessPoolExecutor`` workers,
    and again inside each worker initializer (required on macOS/spawn where
    children do not inherit the parent's compiled code). Concurrent first-touch
    compilation across workers can deadlock or peg CPUs on Numba spinlocks.

    Idempotent: repeat calls are no-ops within a process.
    """
    global _WARMED_UP
    if _WARMED_UP:
        return
    for warm in _NUMBA_WARMUPS:
        warm()
    _WARMED_UP = True
