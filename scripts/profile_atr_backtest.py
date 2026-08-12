#!/usr/bin/env python3
"""Profile ATR backtest hot path: signal gen vs position/exit vs I/O.

Reports cProfile top callees and a manual wall-time split on ~10k bars.
Also contrasts the old O(n^2) per-bar ``generate_signal`` walk against the
current precomputed-signal + array engine.
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from data.storage.parquet_store import ParquetStore
from engine.backtest.atr_engine import Backtester
from engine.backtest.exits import calculate_chandelier_exit
from engine.indicators.atr import atr as atr_indicator
from engine.strategies.donchian_atr import DonchianAtrStrategy


def _synthetic_ohlcv(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 0.002, n)
    closes = 50_000.0 * np.cumprod(1.0 + returns)
    noise = rng.uniform(50.0, 200.0, n)
    base = pd.Timestamp("2020-01-01", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(base, periods=n, freq="4h"),
            "open": closes - noise * 0.2,
            "high": closes + noise,
            "low": closes - noise,
            "close": closes,
            "volume": rng.uniform(100.0, 5000.0, n),
        }
    )


def _load_df(n_bars: int, parquet_dir: str, symbol: str, timeframe: str) -> pd.DataFrame:
    store = ParquetStore(parquet_dir)
    try:
        df = store.load(symbol, timeframe)
    except Exception:
        df = None
    if df is None or getattr(df, "empty", True):
        print(f"No parquet for {symbol} {timeframe}; using synthetic {n_bars} bars")
        return _synthetic_ohlcv(n_bars)
    df = df.sort_values("timestamp").reset_index(drop=True)
    take = min(n_bars, max(1, int(len(df) * 0.6)))
    out = df.iloc[:take].copy()
    print(f"Loaded {symbol} {timeframe}: {len(out)} bars (of {len(df)} total)")
    return out


def _make_strategy(*, regime: bool = True) -> DonchianAtrStrategy:
    return DonchianAtrStrategy(
        donchian_period=20,
        atr_period=14,
        atr_mult_sl=2.0,
        rr=2.0,
        side="long_only",
        adx_threshold=25.0,
        vol_percentile_min=0.5,
        use_regime_filter=regime,
        exit_mode="chandelier",
        atr_mult_trail=2.0,
    )


def _make_bt(strat: DonchianAtrStrategy, exit_mode: str = "chandelier") -> Backtester:
    return Backtester(
        strat,
        atr_period=int(strat.atr_period),
        sl_atr_mult=float(strat.atr_mult_sl),
        tp_atr_mult=float(strat.atr_mult_sl) * float(strat.rr),
        exit_mode=exit_mode,  # type: ignore[arg-type]
        atr_mult_trail=float(strat.atr_mult_trail),
    )


def _time_walk_signals(df: pd.DataFrame, strat: DonchianAtrStrategy, warmup: int) -> float:
    """Old hotspot: per-bar generate_signal on growing slices."""
    strat.prepare(df)
    t0 = time.perf_counter()
    for i in range(warmup, len(df) - 1):
        strat.generate_signal(df.iloc[: i + 1])
    return time.perf_counter() - t0


def _time_array_signals(df: pd.DataFrame, strat: DonchianAtrStrategy) -> float:
    strat.prepare(df)
    t0 = time.perf_counter()
    strat.generate_signal_arrays(df)
    return time.perf_counter() - t0


def _timed_run_split(df: pd.DataFrame, exit_mode: str = "chandelier") -> dict[str, float]:
    strat = _make_strategy()
    bt = _make_bt(strat, exit_mode=exit_mode)
    times = {"prepare_atr": 0.0, "signals": 0.0, "position_loop": 0.0, "total": 0.0}

    t_all = time.perf_counter()
    data = bt._prepare(df)
    warmup = bt._warmup()

    t0 = time.perf_counter()
    atr_vals = atr_indicator(data, bt.atr_period)
    strat.prepare(data)
    times["prepare_atr"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    buys, sells = bt._signal_arrays(data, warmup)
    times["signals"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if exit_mode == "chandelier":
        opens = data["open"].to_numpy(dtype=np.float64, copy=False)
        highs = data["high"].to_numpy(dtype=np.float64, copy=False)
        lows = data["low"].to_numpy(dtype=np.float64, copy=False)
        closes = data["close"].to_numpy(dtype=np.float64, copy=False)
        atrs = atr_vals.to_numpy(dtype=np.float64, copy=True)
        entries, signal_exits, _ = bt._fill_time_masks(buys, sells, atrs, warmup)
        calculate_chandelier_exit(
            highs,
            lows,
            closes,
            atrs,
            entries,
            signal_exits,
            True,
            float(bt.atr_mult_trail),
        )
        cached = (buys, sells)
        bt._signal_arrays = lambda _d, _w: cached  # type: ignore[method-assign]
        _ = bt._run_chandelier_fast(data, atr_vals, warmup)
        _ = opens  # silence unused (arrays used above)
    else:
        cached = (buys, sells)
        bt._signal_arrays = lambda _d, _w: cached  # type: ignore[method-assign]
        _ = bt._run_legacy(data, atr_vals, warmup, allow_short=False)
    times["position_loop"] = time.perf_counter() - t0
    times["total"] = time.perf_counter() - t_all
    return times


def _run_cprofile(df: pd.DataFrame, exit_mode: str, top: int = 25) -> str:
    strat = _make_strategy()
    bt = _make_bt(strat, exit_mode=exit_mode)
    pr = cProfile.Profile()
    pr.enable()
    result = bt.run(df)
    pr.disable()
    buf = StringIO()
    stats = pstats.Stats(pr, stream=buf).sort_stats("cumulative")
    stats.print_stats(top)
    print(
        f"cProfile run: trades={result.total_trades} expectancy_r={result.expectancy_r:.4f}"
    )
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-bars", type=int, default=10_000)
    parser.add_argument("--parquet-dir", default="data/parquet")
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument(
        "--exit-mode",
        default="chandelier",
        choices=["fixed_rr", "chandelier", "partial_tp"],
    )
    parser.add_argument("--no-regime", action="store_true")
    parser.add_argument("--profile-top", type=int, default=25)
    args = parser.parse_args()

    df = _load_df(args.n_bars, args.parquet_dir, args.symbol, args.timeframe)
    strat = _make_strategy(regime=not args.no_regime)
    warmup = max(strat.warmup_bars(), 15)

    print("\n=== Manual timer split ===")
    walk_s = _time_walk_signals(df, _make_strategy(regime=not args.no_regime), warmup)
    arr_s = _time_array_signals(df, _make_strategy(regime=not args.no_regime))
    print(f"  Old walk generate_signal (O(n^2)): {walk_s:.3f}s")
    print(f"  New generate_signal_arrays:        {arr_s:.3f}s")
    if arr_s > 0:
        print(f"  Signal speedup:                    {walk_s / arr_s:.1f}x")

    split = _timed_run_split(df, exit_mode=args.exit_mode)
    total = split["total"] or 1e-9
    print(f"\n  Instrumented Backtester path ({args.exit_mode}):")
    for k in ("prepare_atr", "signals", "position_loop", "total"):
        pct = 100.0 * split[k] / total
        print(f"    {k:16s} {split[k]:8.3f}s  ({pct:5.1f}%)")

    print("\n=== End-to-end Backtester.run ===")
    # Warm numba JIT
    warm_df = df.iloc[: min(500, len(df))].copy()
    _ = _make_bt(_make_strategy(regime=not args.no_regime), exit_mode=args.exit_mode).run(
        warm_df
    )

    bt_new = _make_bt(_make_strategy(regime=not args.no_regime), exit_mode=args.exit_mode)
    t0 = time.perf_counter()
    res = bt_new.run(df)
    e2e = time.perf_counter() - t0
    print(f"  wall={e2e:.3f}s  trades={res.total_trades}  bars={len(df)}")

    # Old baseline: walk signals + legacy position loop (no chandelier numba path)
    bt_old = _make_bt(_make_strategy(regime=not args.no_regime), exit_mode=args.exit_mode)
    data = bt_old._prepare(df)
    atr_vals = atr_indicator(data, bt_old.atr_period)
    bt_old.strategy.prepare(data)
    bt_old._signal_arrays = bt_old._walk_signal_arrays  # type: ignore[method-assign]
    t0 = time.perf_counter()
    _ = bt_old._run_legacy(data, atr_vals, bt_old._warmup(), allow_short=False)
    old_e2e = time.perf_counter() - t0
    print(f"  old walk+legacy wall={old_e2e:.3f}s")
    if e2e > 0:
        print(f"  end-to-end speedup={old_e2e / e2e:.1f}x")

    print("\n=== cProfile (cumulative top) ===")
    print(_run_cprofile(df, args.exit_mode, top=args.profile_top))

    out = Path("reports")
    out.mkdir(exist_ok=True)
    summary = out / "atr_backtest_profile_summary.txt"
    speedup = old_e2e / e2e if e2e else float("nan")
    summary.write_text(
        f"bars={len(df)}\n"
        f"exit_mode={args.exit_mode}\n"
        f"walk_signals={walk_s:.4f}s\n"
        f"array_signals={arr_s:.4f}s\n"
        f"e2e_new={e2e:.4f}s\n"
        f"e2e_old_walk_legacy={old_e2e:.4f}s\n"
        f"speedup={speedup:.2f}x\n"
        f"split={split}\n"
    )
    print(f"Wrote {summary}")


if __name__ == "__main__":
    main()
