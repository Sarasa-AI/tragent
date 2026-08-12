#!/usr/bin/env python3
"""Full 972-param fold-0 smoke (fixed_rr, no regime) — proves pool at production scale."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from engine.optimize import DONCHIAN_ATR_WFO_GRID, evaluate_grid_on_train, iter_param_grid


def main() -> int:
    df = pd.read_parquet(ROOT / "data/parquet/ETHUSDT_4h.parquet").iloc[:10774].reset_index(
        drop=True
    )
    grid = dict(DONCHIAN_ATR_WFO_GRID)
    grid["exit_mode"] = ["fixed_rr"]
    print(
        f"n_params={len(iter_param_grid(grid, strategy='donchian_atr'))} bars={len(df)}",
        flush=True,
    )
    t0 = time.perf_counter()
    res = evaluate_grid_on_train(
        df, grid, strategy="donchian_atr", n_jobs=4, use_regime_filter=False
    )
    print(f"done n={len(res)} t={time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
