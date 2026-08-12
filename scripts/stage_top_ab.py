#!/usr/bin/env python3
"""A/B stage_top=100 vs 200 on BTC/USDT 4h arch-compare; compare final top-10."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from data.storage.parquet_store import ParquetStore
from engine.optimize import compare_architectures


def _fingerprints(cands) -> list[str]:
    return [c.params.fingerprint() for c in cands]


def _merge_top10(by_arch: dict, top_n: int = 10) -> list:
    all_cands = [c for cands in by_arch.values() for c in cands]
    robust = [c for c in all_cands if c.flag == "ROBUST"]
    export_pool = robust if robust else all_cands
    export_pool.sort(
        key=lambda c: (
            -(c.test.expectancy_r if c.test is not None else float("-inf")),
            -c.stability_frac,
            -c.stability_score,
        )
    )
    return export_pool[:top_n]


def _cand_row(c, rank: int) -> dict:
    return {
        "rank": rank,
        "fingerprint": c.params.fingerprint(),
        "architecture": getattr(c, "architecture", None),
        "flag": c.flag,
        "oos_expectancy_r": c.test.expectancy_r if c.test is not None else None,
        "stability_frac": c.stability_frac,
        "params": {
            "donchian_period": c.params.donchian_period,
            "atr_period": c.params.atr_period,
            "atr_mult_sl": c.params.atr_mult_sl,
            "rr": c.params.rr,
            "adx_threshold": c.params.adx_threshold,
            "vol_percentile_min": c.params.vol_percentile_min,
            "exit_mode": c.params.exit_mode,
            "atr_mult_trail": c.params.atr_mult_trail,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet-dir", default="data/parquet")
    p.add_argument("--symbol", default="BTC/USDT")
    p.add_argument("--timeframe", default="4h")
    p.add_argument("--days", type=int, default=3000)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--report-dir", default="reports")
    args = p.parse_args()

    store = ParquetStore(args.parquet_dir)
    df = store.load(args.symbol, args.timeframe)
    df = df.sort_values("timestamp").reset_index(drop=True)
    # Match prior BTC arch-compare window (~days of 4h bars).
    if args.days > 0:
        n = min(len(df), int(args.days * 24 / 4) + 50)
        df = df.iloc[-n:].reset_index(drop=True)
    print(f"Loaded {args.symbol} {args.timeframe}: {len(df)} bars")

    results: dict[int, dict] = {}
    for stage_top in (200, 100):
        print(f"\n========== stage_top={stage_top} ==========")
        t0 = time.perf_counter()
        _summary, by_arch = compare_architectures(
            df,
            top=args.top,
            n_jobs=args.n_jobs,
            stage_top=stage_top,
        )
        elapsed = time.perf_counter() - t0
        top10 = _merge_top10(by_arch, top_n=args.top)
        fps = _fingerprints(top10)
        results[stage_top] = {
            "elapsed_s": elapsed,
            "fingerprints": fps,
            "candidates": [_cand_row(c, i) for i, c in enumerate(top10, start=1)],
            "per_arch_top": {
                k: _fingerprints(v) for k, v in by_arch.items()
            },
        }
        print(f"stage_top={stage_top} done in {elapsed:.1f}s; top-10 fps={fps}")

    fps_200 = results[200]["fingerprints"]
    fps_100 = results[100]["fingerprints"]
    identical = fps_200 == fps_100
    same_set = set(fps_200) == set(fps_100)

    report = {
        "symbol": args.symbol,
        "timeframe": args.timeframe,
        "bars": len(df),
        "identical_ordered_top10": identical,
        "identical_set_top10": same_set,
        "stage_top_200": results[200],
        "stage_top_100": results[100],
        "recommendation": (
            "change DEFAULT_STAGE_TOP to 100"
            if identical
            else (
                "leave DEFAULT_STAGE_TOP at 200 (top-10 changed)"
                if not same_set
                else "top-10 same set but different order; leave at 200"
            )
        ),
    }

    out = Path(args.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "stage_top_ab_BTC_USDT_4h.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nidentical_ordered_top10={identical}")
    print(f"identical_set_top10={same_set}")
    print(f"recommendation: {report['recommendation']}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
