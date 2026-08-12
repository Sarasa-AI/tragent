#!/usr/bin/env python3
"""Benchmark serial vs parallel mid/full grids; write results to reports/."""
from __future__ import annotations

import sys
import time
import traceback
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
    grid["adx_threshold"] = [25]
    grid["vol_percentile_min"] = [0.5]
    n = len(iter_param_grid(grid, strategy="donchian_atr"))
    print(f"n_params={n} bars={len(df)}", flush=True)

    for nj in (1, 2, 4):
        t0 = time.perf_counter()
        try:
            res = evaluate_grid_on_train(
                df, grid, strategy="donchian_atr", n_jobs=nj, use_regime_filter=False
            )
            print(
                f"n_jobs={nj} ok n={len(res)} t={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        except Exception:
            print(f"n_jobs={nj} FAIL after {time.perf_counter() - t0:.1f}s", flush=True)
            traceback.print_exc()
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
