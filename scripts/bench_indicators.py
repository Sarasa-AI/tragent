#!/usr/bin/env python3
"""Benchmark indicator suite on 1M bars."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from engine.config import ADXParams, ATRParams, BollingerParams, EMAParams, RSIParams, SMAParams
from engine.indicators.adx import adx
from engine.indicators.atr import atr, atr_normalized
from engine.indicators.bollinger import bollinger_bands
from engine.indicators.ma import ema, sma
from engine.indicators.rsi import rsi


def generate_ohlcv(n: int = 1_000_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 0.001, n)
    closes = 100.0 * np.cumprod(1 + returns)
    noise = rng.uniform(0.1, 0.5, n)
    base = pd.Timestamp("2020-01-01", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(base, periods=n, freq="4h"),
            "open": closes - noise * 0.2,
            "high": closes + noise,
            "low": closes - noise,
            "close": closes,
            "volume": rng.uniform(1000, 5000, n),
            "symbol": "BTC/USDT",
            "market_type": "crypto",
            "timeframe": "4h",
        }
    )


def bench(name: str, fn) -> float:
    t0 = time.perf_counter()
    fn()
    elapsed = time.perf_counter() - t0
    print(f"  {name}: {elapsed:.3f}s")
    return elapsed


def main() -> None:
    print("Generating 1M-bar OHLCV...")
    df = generate_ohlcv()
    print(f"Bars: {len(df):,}")

    timings: list[float] = []
    print("\nIndicator benchmarks:")

    timings.append(bench("SMA(20)", lambda: sma(df, SMAParams(20))))
    timings.append(bench("EMA(20)", lambda: ema(df, EMAParams(20))))
    timings.append(bench("RSI(14)", lambda: rsi(df, RSIParams(14))))
    timings.append(bench("ATR(14)", lambda: atr(df, ATRParams(14))))
    timings.append(bench("ATR norm", lambda: atr_normalized(df, ATRParams(14))))
    timings.append(bench("Bollinger(20)", lambda: bollinger_bands(df, BollingerParams(20, 2.0))))
    timings.append(bench("ADX(14)", lambda: adx(df, ADXParams(14))))

    total = sum(timings)
    print(f"\nTotal: {total:.3f}s")
    target = 2.0
    if total < target:
        print(f"PASS: under {target}s target")
    else:
        print(f"WARN: exceeds {target}s target (Apple Silicon may vary)")


if __name__ == "__main__":
    main()
