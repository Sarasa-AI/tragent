#!/usr/bin/env python3
"""Benchmark ATR backtest: old walk+legacy vs optimized engine on ~10k bars."""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data.storage.parquet_store import ParquetStore
from engine.backtest.atr_engine import Backtester
from engine.indicators.atr import atr as atr_indicator
from engine.strategies.donchian_atr import DonchianAtrStrategy


def _synthetic(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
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


def _load(n_bars: int, parquet_dir: str, symbol: str, timeframe: str) -> pd.DataFrame:
    store = ParquetStore(parquet_dir)
    try:
        df = store.load(symbol, timeframe)
    except Exception:
        df = None
    if df is None or getattr(df, "empty", True):
        print(f"No parquet; synthetic {n_bars} bars")
        return _synthetic(n_bars)
    df = df.sort_values("timestamp").reset_index(drop=True)
    take = min(n_bars, max(1, int(len(df) * 0.6)))
    print(f"Loaded {symbol} {timeframe}: {len(df.iloc[:take])} bars")
    return df.iloc[:take].copy()


def _strat(exit_mode: str) -> DonchianAtrStrategy:
    return DonchianAtrStrategy(
        donchian_period=20,
        atr_period=14,
        atr_mult_sl=2.0,
        rr=2.0,
        side="long_only",
        use_regime_filter=True,
        exit_mode=exit_mode,
        atr_mult_trail=2.0,
    )


def _bt(strat: DonchianAtrStrategy) -> Backtester:
    return Backtester(
        strat,
        atr_period=int(strat.atr_period),
        sl_atr_mult=float(strat.atr_mult_sl),
        tp_atr_mult=float(strat.atr_mult_sl) * float(strat.rr),
        exit_mode=strat.exit_mode,  # type: ignore[arg-type]
        atr_mult_trail=float(strat.atr_mult_trail),
    )


def _time_new(df: pd.DataFrame, exit_mode: str) -> float:
    bt = _bt(_strat(exit_mode))
    t0 = time.perf_counter()
    bt.run(df)
    return time.perf_counter() - t0


def _time_old(df: pd.DataFrame, exit_mode: str) -> float:
    bt = _bt(_strat(exit_mode))
    data = bt._prepare(df)
    atr_vals = atr_indicator(data, bt.atr_period)
    bt.strategy.prepare(data)
    bt._signal_arrays = bt._walk_signal_arrays  # type: ignore[method-assign]
    t0 = time.perf_counter()
    bt._run_legacy(data, atr_vals, bt._warmup(), allow_short=False)
    return time.perf_counter() - t0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-bars", type=int, default=10_000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--parquet-dir", default="data/parquet")
    p.add_argument("--symbol", default="BTC/USDT")
    p.add_argument("--timeframe", default="4h")
    p.add_argument(
        "--exit-mode",
        default="chandelier",
        choices=["fixed_rr", "chandelier", "partial_tp"],
    )
    args = p.parse_args()

    df = _load(args.n_bars, args.parquet_dir, args.symbol, args.timeframe)

    # Warm JIT / caches
    warm = df.iloc[: min(800, len(df))].copy()
    _ = _time_new(warm, args.exit_mode)
    _ = _time_old(warm, args.exit_mode)

    old_times = [_time_old(df, args.exit_mode) for _ in range(args.repeats)]
    new_times = [_time_new(df, args.exit_mode) for _ in range(args.repeats)]
    old_med = statistics.median(old_times)
    new_med = statistics.median(new_times)
    speedup = old_med / new_med if new_med > 0 else float("nan")

    print(f"\nbars={len(df)} exit_mode={args.exit_mode} repeats={args.repeats}")
    print(f"  old walk+legacy: {[round(t, 3) for t in old_times]}  median={old_med:.3f}s")
    print(f"  new optimized:   {[round(t, 3) for t in new_times]}  median={new_med:.3f}s")
    print(f"  speedup: {speedup:.1f}x")

    out = Path("reports")
    out.mkdir(exist_ok=True)
    path = out / "atr_backtest_bench.txt"
    path.write_text(
        f"bars={len(df)}\n"
        f"exit_mode={args.exit_mode}\n"
        f"old_times={old_times}\n"
        f"new_times={new_times}\n"
        f"old_median={old_med:.6f}\n"
        f"new_median={new_med:.6f}\n"
        f"speedup={speedup:.4f}\n"
    )
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
