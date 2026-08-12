#!/usr/bin/env python3
"""
Mathematical audit of look-ahead / leakage contracts.

Causality contract
------------------
- Entry signals (close-time): ``signal[t]`` may use closed bar ``t`` OHLC /
  indicators; must have zero dependency on bars ``> t``. Fills at open of
  ``t+1``.
- Trail ATR (lagged): on bar ``i``, chandelier / post-partial trail uses
  ``ATR[i-1]`` only — never same-bar ``ATR[i]``.
- Extremes: same-bar H/L may ratchet the trail and trigger stops.

Exit codes: 0 = all checks passed; 1 = one or more failures.
Use ``--all`` to run every check even after a failure class.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.backtest.atr_engine import Backtester  # noqa: E402
from engine.backtest.exits import (  # noqa: E402
    EXIT_STOP,
    calculate_chandelier_exit,
    chandelier_stop_long,
)
from engine.config import ADXParams, ATRParams  # noqa: E402
from engine.indicators.adx import adx  # noqa: E402
from engine.indicators.atr import atr  # noqa: E402
from engine.regime_filter import compute_regime_mask  # noqa: E402
from engine.strategies.base import BaseStrategy, Signal  # noqa: E402
from engine.strategies.donchian_atr import DonchianAtrStrategy  # noqa: E402
from tests.conftest import assert_no_lookahead_series, make_ohlcv  # noqa: E402


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class AuditReport:
    results: list[CheckResult] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.results.append(CheckResult(name=name, passed=passed, detail=detail))

    @property
    def ok(self) -> bool:
        return all(r.passed for r in self.results)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class ScriptedStrategy(BaseStrategy):
    """Emit predetermined signals keyed by bar index (len(df)-1)."""

    def __init__(self, signals: dict[int, Signal], allow_short: bool = False) -> None:
        super().__init__()
        self._signals = signals
        self.allow_short = allow_short

    def warmup_bars(self) -> int:
        return 2

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        return self._signals.get(len(df) - 1, Signal.HOLD)


def _assert_arrays_equal(a: np.ndarray, b: np.ndarray, label: str) -> None:
    if a.shape != b.shape:
        raise AssertionError(f"{label}: shape {a.shape} != {b.shape}")
    if not np.array_equal(a, b):
        diff = np.where(a != b)[0]
        raise AssertionError(f"{label}: mismatch at indices {diff[:10].tolist()}…")


def _donchian_channels(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    return pd.DataFrame(
        {
            "upper": high.rolling(period).max().shift(1),
            "lower": low.rolling(period).min().shift(1),
        }
    )


# ---------------------------------------------------------------------------
# Check A — signal future independence
# ---------------------------------------------------------------------------


def check_signal_truncation(df: pd.DataFrame) -> None:
    """buys/sells through t equal when computed on df[:t+1] vs full frame."""
    for use_regime in (False, True):
        strat = DonchianAtrStrategy(
            donchian_period=10,
            atr_period=14,
            use_regime_filter=use_regime,
            ema_period=50 if use_regime else 200,
            vol_lookback=30 if use_regime else 100,
        )
        warmup = strat.warmup_bars()
        if len(df) < warmup + 30:
            raise AssertionError(f"need >= {warmup + 30} bars for regime={use_regime}")

        buys_full, sells_full = strat.generate_signal_arrays(df)
        # Sample checkpoints across the series (skip last — no fill partner).
        checkpoints = sorted(
            {
                warmup + 5,
                warmup + 20,
                len(df) // 2,
                len(df) - 5,
            }
        )
        for t in checkpoints:
            if t < warmup or t >= len(df):
                continue
            # Fresh strategy so regime cache is not shared across lengths.
            s = DonchianAtrStrategy(
                donchian_period=10,
                atr_period=14,
                use_regime_filter=use_regime,
                ema_period=50 if use_regime else 200,
                vol_lookback=30 if use_regime else 100,
            )
            buys_t, sells_t = s.generate_signal_arrays(df.iloc[: t + 1].copy())
            _assert_arrays_equal(
                buys_full[: t + 1], buys_t, f"buys regime={use_regime} t={t}"
            )
            _assert_arrays_equal(
                sells_full[: t + 1], sells_t, f"sells regime={use_regime} t={t}"
            )


def check_signal_future_perturbation(df: pd.DataFrame) -> None:
    """Perturbing OHLC at t+1 must not change signals through t."""
    strat = DonchianAtrStrategy(
        donchian_period=10,
        atr_period=14,
        use_regime_filter=False,
    )
    warmup = strat.warmup_bars()
    buys_base, sells_base = strat.generate_signal_arrays(df)

    for t in (warmup + 10, len(df) // 2, len(df) - 3):
        if t < warmup or t + 1 >= len(df):
            continue
        pert = df.copy()
        # Extreme future price shock at t+1 only.
        pert.loc[t + 1, "open"] *= 10.0
        pert.loc[t + 1, "high"] *= 10.0
        pert.loc[t + 1, "low"] *= 10.0
        pert.loc[t + 1, "close"] *= 10.0
        s = DonchianAtrStrategy(
            donchian_period=10,
            atr_period=14,
            use_regime_filter=False,
        )
        buys_p, sells_p = s.generate_signal_arrays(pert)
        _assert_arrays_equal(buys_base[: t + 1], buys_p[: t + 1], f"buys pert t={t}")
        _assert_arrays_equal(sells_base[: t + 1], sells_p[: t + 1], f"sells pert t={t}")


# ---------------------------------------------------------------------------
# Check B — trail ATR lag
# ---------------------------------------------------------------------------


def check_kernel_uses_lagged_atr() -> None:
    """Spiked ATR[i] must not widen the trail; stop uses ATR[i-1]."""
    highs = np.array([100.0, 105.0, 120.0], dtype=np.float64)
    lows = np.array([99.0, 100.0, 99.0], dtype=np.float64)
    closes = np.array([100.0, 104.0, 100.0], dtype=np.float64)
    atrs = np.array([10.0, 10.0, 50.0], dtype=np.float64)
    entries = np.array([False, True, False], dtype=np.bool_)
    signal_exits = np.zeros(3, dtype=np.bool_)

    exits, prices, reasons = calculate_chandelier_exit(
        highs, lows, closes, atrs, entries, signal_exits, True, 2.0
    )
    if not exits[2] or reasons[2] != EXIT_STOP:
        raise AssertionError("expected stop exit on spiked-ATR bar")
    expected = chandelier_stop_long(120.0, atr=10.0, mult=2.0, floor=float("-inf"))
    if not np.isclose(prices[2], expected):
        raise AssertionError(
            f"trail used wrong ATR: exit={prices[2]} expected={expected} (lag ATR=10)"
        )


def check_kernel_truncation_invariance() -> None:
    n = 40
    rng = np.random.default_rng(7)
    highs = 100.0 + rng.random(n) * 10.0
    lows = highs - (1.0 + rng.random(n) * 3.0)
    closes = lows + (highs - lows) * rng.random(n)
    atrs = 5.0 + rng.random(n) * 5.0
    entries = np.zeros(n, dtype=np.bool_)
    entries[3] = True
    signal_exits = np.zeros(n, dtype=np.bool_)

    full_e, full_p, full_r = calculate_chandelier_exit(
        highs, lows, closes, atrs, entries, signal_exits, True, 2.0
    )
    T = 25
    tr_e, tr_p, tr_r = calculate_chandelier_exit(
        highs[:T],
        lows[:T],
        closes[:T],
        atrs[:T],
        entries[:T],
        signal_exits[:T],
        True,
        2.0,
    )
    _assert_arrays_equal(full_e[:T], tr_e, "kernel exits trunc")
    _assert_arrays_equal(full_r[:T], tr_r, "kernel reasons trunc")
    if not np.allclose(full_p[:T], tr_p, equal_nan=True):
        raise AssertionError("kernel exit_prices differ under truncation")


def check_engine_trail_ignores_same_bar_atr() -> None:
    """Backtester chandelier: spike ATR[i] still stops at lag distance."""
    base = pd.Timestamp("2024-01-01", tz="UTC")
    rows: list[tuple[float, float, float, float]] = []
    for _ in range(6):
        rows.append((100.0, 101.0, 99.0, 100.0))
    rows.append((100.0, 105.0, 99.5, 104.0))  # entry
    rows.append((104.0, 120.0, 99.0, 100.0))  # spike ATR bar
    rows.append((100.0, 101.0, 99.0, 100.0))
    n = len(rows)
    df = pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(hours=i) for i in range(n)],
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "volume": [1000.0] * n,
        }
    )
    atr_vals = [np.nan, np.nan] + [10.0] * (n - 2)
    atr_vals[7] = 50.0
    atr_series = pd.Series(atr_vals, dtype=float)

    import engine.backtest.atr_engine as eng

    original = eng.atr_indicator
    eng.atr_indicator = lambda frame, period: atr_series.iloc[: len(frame)].copy()
    try:
        bt = Backtester(
            ScriptedStrategy({5: Signal.BUY}),
            initial_balance=10_000.0,
            fee_pct=0.0,
            slippage_pct=0.0,
            risk_per_trade_pct=1.0,
            atr_period=2,
            sl_atr_mult=1.0,
            exit_mode="chandelier",
            atr_mult_trail=2.0,
        )
        result = bt.run(df)
    finally:
        eng.atr_indicator = original

    if result.total_trades != 1:
        raise AssertionError(f"expected 1 trade, got {result.total_trades}")
    trade = result.trade_records[0]
    if trade.exit_reason != "stop":
        raise AssertionError(f"expected stop, got {trade.exit_reason}")
    if not np.isclose(trade.exit_price, 100.0):
        raise AssertionError(
            f"exit_price={trade.exit_price} — trail likely used same-bar ATR"
        )


def check_partial_tp_trail_lag() -> None:
    """Post-partial trail also uses ATR[i-1] under a same-bar spike."""
    base = pd.Timestamp("2024-01-01", tz="UTC")
    rows: list[tuple[float, float, float, float]] = []
    for _ in range(6):
        rows.append((100.0, 101.0, 99.0, 100.0))
    rows.append((100.0, 101.0, 99.0, 100.5))  # entry
    # Hit partial at 110; then next bar spikes ATR while reverse through lag trail.
    rows.append((100.5, 111.0, 105.0, 110.5))
    # high=120 with lag ATR=10 → stop max(BE=100, 100)=100? mult=1 → 120-10=110
    # Spiked same-bar ATR=50 → 120-50=70; reverse low=109 hits lag stop 110.
    rows.append((110.5, 120.0, 109.0, 110.0))
    rows.append((110.0, 111.0, 109.0, 110.0))
    n = len(rows)
    df = pd.DataFrame(
        {
            "timestamp": [base + pd.Timedelta(hours=i) for i in range(n)],
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "volume": [1000.0] * n,
        }
    )
    atr_vals = [np.nan, np.nan] + [10.0] * (n - 2)
    atr_vals[8] = 50.0  # spike on post-partial trail bar
    atr_series = pd.Series(atr_vals, dtype=float)

    import engine.backtest.atr_engine as eng

    original = eng.atr_indicator
    eng.atr_indicator = lambda frame, period: atr_series.iloc[: len(frame)].copy()
    try:
        bt = Backtester(
            ScriptedStrategy({5: Signal.BUY}),
            initial_balance=10_000.0,
            fee_pct=0.0,
            slippage_pct=0.0,
            risk_per_trade_pct=10.0,
            atr_period=2,
            sl_atr_mult=1.0,
            exit_mode="partial_tp",
            atr_mult_trail=1.0,
        )
        result = bt.run(df)
    finally:
        eng.atr_indicator = original

    if result.total_trades != 1:
        raise AssertionError(f"expected 1 trade, got {result.total_trades}")
    trade = result.trade_records[0]
    if trade.exit_reason != "stop":
        raise AssertionError(f"expected stop, got {trade.exit_reason}")
    if not np.isclose(trade.exit_price, 110.0):
        raise AssertionError(
            f"partial trail exit={trade.exit_price} expected 110 (lag ATR)"
        )


# ---------------------------------------------------------------------------
# Check C — fill timing
# ---------------------------------------------------------------------------


def check_fill_timing(df: pd.DataFrame) -> None:
    strat = DonchianAtrStrategy(
        donchian_period=10,
        atr_period=14,
        use_regime_filter=False,
    )
    warmup = strat.warmup_bars()
    buys, sells = strat.generate_signal_arrays(df)
    atrs = atr(df, 14).to_numpy(dtype=np.float64)
    entries, signal_exits, entry_atr_i = Backtester._fill_time_masks(
        buys, sells, atrs, warmup
    )

    n = len(df)
    if buys[n - 1] or sells[n - 1]:
        # Backtester zeros last bar; generate_signal_arrays may still set it —
        # fill masks must never place fills from last signal bar.
        pass
    # Enforce engine suppression: last bar cannot be a fill source via mask.
    for i in range(warmup, n - 1):
        if buys[i] and atrs[i] == atrs[i] and atrs[i] > 0:
            if not entries[i + 1]:
                raise AssertionError(f"BUY at {i} did not map to entry at {i + 1}")
            if entry_atr_i[i + 1] != i:
                raise AssertionError(f"entry_atr_i[{i + 1}] != signal bar {i}")
        if sells[i]:
            if not signal_exits[i + 1]:
                raise AssertionError(f"SELL at {i} did not map to exit at {i + 1}")

    # No entries/exits on bar 0 from signal (need prior); no last-bar fills from
    # a last-bar signal (mask loop is range(warmup, n-1)).
    if entries[0]:
        raise AssertionError("unexpected entry on bar 0")
    # Last bar may be fill from signal at n-2 — that's fine.
    # But signal at last bar must not create a fill beyond the frame.
    if n >= 2 and (buys[n - 1] or sells[n - 1]):
        # fill would need index n which does not exist — mask must not set it.
        pass

    # Verify Backtester itself clears last-bar signals.
    bt = Backtester(
        strat,
        atr_period=14,
        sl_atr_mult=2.0,
        exit_mode="fixed_rr",
        tp_atr_mult=2.0,
    )
    # Access via running is heavy; check _signal_arrays suppression.
    sb, ss = bt._signal_arrays(df, warmup)
    if sb[n - 1] or ss[n - 1]:
        raise AssertionError("Backtester allowed signal on last bar")
    if sb[:warmup].any() or ss[:warmup].any():
        raise AssertionError("Backtester allowed signal during warmup")


# ---------------------------------------------------------------------------
# Check D — indicators
# ---------------------------------------------------------------------------


def check_indicators(df: pd.DataFrame) -> None:
    assert_no_lookahead_series(atr, df, ATRParams(14), truncate_n=20)
    assert_no_lookahead_series(adx, df, ADXParams(14), truncate_n=20)

    def _channels(frame: pd.DataFrame, _params: object) -> pd.DataFrame:
        return _donchian_channels(frame, period=20)

    assert_no_lookahead_series(_channels, df, None, truncate_n=20)

    def _regime(frame: pd.DataFrame, _params: object) -> pd.Series:
        return compute_regime_mask(
            frame,
            adx_period=14,
            adx_threshold=25.0,
            ema_period=50,
            vol_lookback=30,
            vol_percentile_min=0.5,
        )

    assert_no_lookahead_series(_regime, df, None, truncate_n=20)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


CHECKS: list[tuple[str, object]] = [
    ("A1 signal truncation (Donchian ± regime)", check_signal_truncation),
    ("A2 signal future OHLC perturbation", check_signal_future_perturbation),
    ("B1 kernel lagged-ATR spike gate", lambda df: check_kernel_uses_lagged_atr()),
    ("B2 kernel truncation invariance", lambda df: check_kernel_truncation_invariance()),
    ("B3 engine chandelier lagged ATR", lambda df: check_engine_trail_ignores_same_bar_atr()),
    ("B4 engine partial_tp lagged ATR", lambda df: check_partial_tp_trail_lag()),
    ("C  fill timing (signal t → fill t+1)", check_fill_timing),
    ("D  indicator / regime no-lookahead", check_indicators),
]


def run_audit(*, run_all: bool = False) -> AuditReport:
    report = AuditReport()
    df = make_ohlcv(300, seed=11)

    for name, fn in CHECKS:
        try:
            fn(df)  # type: ignore[operator]
            report.add(name, True, "ok")
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001 — audit collects all failures
            detail = f"{type(exc).__name__}: {exc}"
            report.add(name, False, detail)
            print(f"FAIL  {name}")
            print(f"      {detail}")
            if not run_all:
                print("\n(Stopping on first failure class; pass --all to continue.)")
                break
            traceback.print_exc()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run every check even after failures",
    )
    args = parser.parse_args()

    print("Look-ahead / leakage audit")
    print("Contract: close-time entries; trail ATR = ATR[i-1] on bar i")
    print("-" * 60)
    report = run_audit(run_all=args.all)
    print("-" * 60)
    n_pass = sum(1 for r in report.results if r.passed)
    n_fail = sum(1 for r in report.results if not r.passed)
    n_skip = len(CHECKS) - len(report.results)
    print(
        f"Results: {n_pass} passed, {n_fail} failed"
        + (f", {n_skip} skipped" if n_skip else "")
    )
    return 0 if report.ok and n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
