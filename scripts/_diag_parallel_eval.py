#!/usr/bin/env python3
"""One-shot diagnostic: parallel fold-0 style eval (fixed_rr, 972 params)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from engine.optimize import DONCHIAN_ATR_WFO_GRID, evaluate_grid_on_train


def main() -> int:
    df = pd.read_parquet(ROOT / "data/parquet/ETHUSDT_4h.parquet")
    train = df.iloc[:2000].reset_index(drop=True)  # shorter for smoke
    grid = dict(DONCHIAN_ATR_WFO_GRID)
    grid["exit_mode"] = ["fixed_rr"]
    # Shrink axes for faster smoke while still exercising the pool path.
    grid["donchian_period"] = [20, 30]
    grid["atr_period"] = [14]
    grid["adx_threshold"] = [25]
    grid["vol_percentile_min"] = [0.5]
    print(f"bars={len(train)} starting n_jobs=4", flush=True)
    t0 = time.perf_counter()
    res = evaluate_grid_on_train(
        train,
        grid,
        strategy="donchian_atr",
        n_jobs=4,
        use_regime_filter=True,
    )
    print(f"done n={len(res)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
