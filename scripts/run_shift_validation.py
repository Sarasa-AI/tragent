#!/usr/bin/env python3
"""
Shift-validation driver — re-run WFO with every model input delayed one candle.

Purpose
-------
Architectures C (``regime_chandelier``) and D (``regime_partial_tp``) on
ETH/USDT 4h were flagged ``LEAKAGE_SUSPECT`` by the multisymbol consolidation
because their walk-forward efficiency exceeded 1.0 (OOS expectancy above IS
expectancy). This script decides whether that flag was real by re-running the
*identical* optimization with ``feature_shift=1``: ATR, ADX, Donchian bands,
the EMA-200 direction flag, the ATR volatility percentile, and the regime mask
derived from them are all delayed by exactly one bar.

Both arms (baseline ``feature_shift=0`` and shifted ``feature_shift=1``) run in
this process against the same frame, so the one bar of delay is the only
difference between them.

Reproducibility
---------------
The original production run clipped the parquet frame with a wall-clock cutoff
(``now() - days``), which is not reproducible after the fact. This script pins
the window explicitly instead:

    --start 2018-05-18T20:00:00Z   (default; yields the original 17,956 bars)

Pass ``--start``/``--end``/``--bars`` to choose a different window; whatever is
chosen is applied identically to both arms and recorded in the output JSON.

Outputs (never touches the original artifacts)
----------------------------------------------
    reports/shift_validation/shift_validation_<SYMBOL>_<TF>.json
    reports/shift_validation/shift_validation_<SYMBOL>_<TF>.csv
    reports/shift_validation/shift_validation_<SYMBOL>_<TF>.md
    reports/shift_validation/shift_validation_run.log

Usage
-----
    python3 scripts/run_shift_validation.py --n-jobs 4
    python3 scripts/run_shift_validation.py --architectures regime_partial_tp
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.storage.parquet_store import ParquetStore  # noqa: E402
from engine.feature_shift import LEAKAGE_PROBE_SHIFT  # noqa: E402
from engine.optimize import (  # noqa: E402
    ARCHITECTURE_ARM_LETTER,
    DEFAULT_N_FOLDS,
    DEFAULT_STAGE_TOP,
    DEFAULT_WF_SPLIT,
    DonchianAtrParamSet,
)
from engine.validation import format_shift_report, run_shift_validation  # noqa: E402

# Architecture C and D — the two arms validated on 4h and flagged LEAKAGE_SUSPECT.
DEFAULT_ARCHITECTURES = ("regime_chandelier", "regime_partial_tp")

# Window start that reproduces the original run's 17,956-bar ETH/USDT 4h frame.
DEFAULT_START = "2018-05-18T20:00:00Z"

DEFAULT_OUT_DIR = "reports/shift_validation"


def _log_factory(log_path: Path):
    def _log(msg: str = "") -> None:
        text = str(msg)
        print(text, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(text + "\n")

    return _log


def load_window(
    *,
    parquet_dir: str,
    symbol: str,
    timeframe: str,
    start: str | None,
    end: str | None,
    bars: int | None,
) -> pd.DataFrame:
    """Load a deterministic OHLCV window — no wall-clock dependence."""
    df = ParquetStore(parquet_dir).load(symbol, timeframe)
    if df.empty:
        raise SystemExit(
            f"no cached OHLCV for {symbol} {timeframe} under {parquet_dir!r}; "
            f"fetch it before running the shift validation"
        )
    ts = pd.to_datetime(df["timestamp"], utc=True)
    if start:
        df = df.loc[ts >= pd.Timestamp(start)]
        ts = pd.to_datetime(df["timestamp"], utc=True)
    if end:
        df = df.loc[ts <= pd.Timestamp(end)]
    df = df.reset_index(drop=True)
    if bars is not None and bars > 0:
        df = df.tail(bars).reset_index(drop=True)
    if len(df) < 500:
        raise SystemExit(
            f"window too short for WFO: {len(df)} bars after start={start!r} "
            f"end={end!r} bars={bars!r}"
        )
    return df


def load_stored_artifacts(
    *,
    report_dir: Path,
    symbol: str,
    timeframe: str,
    architectures: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Read the ORIGINAL production metrics for cross-reference (read-only).

    Pulls the best-per-arm comparative summary written by the production WFO and
    the ``leakage_flag`` recorded by the multisymbol consolidation. Nothing here
    is rewritten — these files are the untouched originals.
    """
    stem = f"{symbol.replace('/', '_')}_{timeframe}"
    summary_path = report_dir / f"wfo_comparative_summary_{stem}.csv"
    out: dict[str, dict[str, Any]] = {}
    if not summary_path.exists():
        return out

    df = pd.read_csv(summary_path)
    for _, row in df.iterrows():
        key = str(row.get("architecture_key", ""))
        if key not in architectures:
            continue
        out[key] = {
            "profit_factor": _maybe_float(row.get("profit_factor")),
            "win_rate": _maybe_float(row.get("win_rate")),
            "expectancy_r": _maybe_float(row.get("expectancy_r")),
            "max_drawdown_pct": _maybe_float(row.get("max_drawdown_pct")),
            "total_trades": _maybe_int(row.get("total_trades")),
            "wfo_efficiency": _maybe_float(row.get("wfo_efficiency")),
            "stability_frac": _maybe_float(row.get("stability_frac")),
            "flag": _maybe_str(row.get("flag")),
            "source": str(summary_path.relative_to(ROOT)),
        }

    # Overlay the consolidation's leakage flag when available.
    multi = report_dir / "wfo_arch_compare_multisymbol_summary.json"
    if multi.exists():
        payload = json.loads(multi.read_text(encoding="utf-8"))
        display = symbol.split("/")[0]
        cells = payload.get("cells", {}).get(display, {})
        for arch_key in architectures:
            arm = ARCHITECTURE_ARM_LETTER[arch_key]
            cell = cells.get(arm)
            if cell and arch_key in out:
                out[arch_key]["leakage_flag"] = cell.get("leakage_flag")
                out[arch_key]["source_leakage"] = str(multi.relative_to(ROOT))
    return out


def _maybe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _maybe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _maybe_str(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return str(value)


def load_validated_params(
    *,
    report_dir: Path,
    symbol: str,
    timeframe: str,
    architectures: tuple[str, ...],
) -> dict[str, DonchianAtrParamSet]:
    """Recover the ORIGINAL validated parameter set per architecture, if recorded.

    The production top-N export retained only the arms that made the
    cross-architecture robust pool, so some architectures have no stored
    parameters. Those are simply absent from the returned mapping and the harness
    falls back to the baseline re-run's winner, labelling it accordingly. Nothing
    is guessed.
    """
    stem = f"{symbol.replace('/', '_')}_{timeframe}"
    arch_json = report_dir / f"wfo_arch_compare_{stem}.json"
    out: dict[str, DonchianAtrParamSet] = {}
    if not arch_json.exists():
        return out
    payload = json.loads(arch_json.read_text(encoding="utf-8"))
    for arch_key in architectures:
        rows = [r for r in payload if str(r.get("architecture")) == arch_key]
        if not rows:
            continue
        rows.sort(key=lambda r: int(r.get("rank", 10**6)))
        row = rows[0]
        try:
            out[arch_key] = DonchianAtrParamSet(
                donchian_period=int(row["donchian_period"]),
                atr_period=int(row["atr_period"]),
                atr_mult_sl=float(row["atr_mult_sl"]),
                rr=float(row["rr"]),
                side=str(row["side"]),
                adx_threshold=float(row["adx_threshold"]),
                vol_percentile_min=float(row["vol_percentile_min"]),
                exit_mode=str(row["exit_mode"]),
                atr_mult_trail=float(row.get("atr_mult_trail") or 2.0),
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def write_csv(path: Path, results: list[Any]) -> None:
    rows: list[dict[str, Any]] = []
    for res in results:
        if res.fixed_probe is not None:
            for delta in res.fixed_probe.deltas:
                rows.append(
                    {
                        "probe": "fixed_params",
                        "architecture": res.architecture,
                        "arm": res.arm,
                        "symbol": res.symbol,
                        "timeframe": res.timeframe,
                        "bars": res.bars,
                        "metric": delta.metric,
                        "original": delta.original,
                        "shifted": delta.shifted,
                        "abs_change": delta.absolute,
                        "pct_change": delta.percent,
                        "probe_verdict": res.fixed_probe.verdict,
                        "final_verdict": res.verdict,
                    }
                )
        for delta in res.deltas:
            rows.append(
                {
                    "probe": "reoptimized",
                    "architecture": res.architecture,
                    "arm": res.arm,
                    "symbol": res.symbol,
                    "timeframe": res.timeframe,
                    "bars": res.bars,
                    "metric": delta.metric,
                    "original": delta.original,
                    "shifted": delta.shifted,
                    "abs_change": delta.absolute,
                    "pct_change": delta.percent,
                    "probe_verdict": res.reoptimized_verdict,
                    "final_verdict": res.verdict,
                }
            )
    fieldnames = [
        "probe",
        "architecture",
        "arm",
        "symbol",
        "timeframe",
        "bars",
        "metric",
        "original",
        "shifted",
        "abs_change",
        "pct_change",
        "probe_verdict",
        "final_verdict",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__ and __doc__.splitlines()[1])
    p.add_argument("--symbol", default="ETH/USDT")
    p.add_argument("--timeframe", default="4h")
    p.add_argument("--parquet-dir", default="data/parquet")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--architectures",
        nargs="+",
        default=list(DEFAULT_ARCHITECTURES),
        help="architecture keys to validate (default: arch C and D)",
    )
    p.add_argument("--start", default=DEFAULT_START, help="inclusive ISO window start")
    p.add_argument("--end", default=None, help="inclusive ISO window end")
    p.add_argument("--bars", type=int, default=None, help="keep only the last N bars")
    p.add_argument("--wf-split", type=float, default=DEFAULT_WF_SPLIT)
    p.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    p.add_argument("--stage-top", type=int, default=DEFAULT_STAGE_TOP)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--initial-balance", type=float, default=10_000.0)
    p.add_argument("--fee-pct", type=float, default=0.00075)
    p.add_argument("--slippage-pct", type=float, default=0.0005)
    p.add_argument("--risk-per-trade", type=float, default=1.0)
    p.add_argument(
        "--probe-shift",
        type=int,
        default=LEAKAGE_PROBE_SHIFT,
        help="bars of feature delay for the shifted arm (default 1)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    report_dir = Path(args.report_dir)
    if not report_dir.is_absolute():
        report_dir = ROOT / report_dir

    log_path = out_dir / "shift_validation_run.log"
    log_path.write_text(
        "# shift-validation run\n", encoding="utf-8"
    )
    log = _log_factory(log_path)

    architectures = tuple(args.architectures)
    df = load_window(
        parquet_dir=args.parquet_dir,
        symbol=args.symbol,
        timeframe=args.timeframe,
        start=args.start,
        end=args.end,
        bars=args.bars,
    )
    ts = pd.to_datetime(df["timestamp"], utc=True)
    log(
        f"window: {args.symbol} {args.timeframe} bars={len(df)} "
        f"[{ts.iloc[0]} .. {ts.iloc[-1]}]"
    )
    log(
        f"config: wf_split={args.wf_split} n_folds={args.n_folds} "
        f"stage_top={args.stage_top} top={args.top} n_jobs={args.n_jobs} "
        f"probe_shift={args.probe_shift}"
    )
    log(f"architectures: {list(architectures)}")

    stored = load_stored_artifacts(
        report_dir=report_dir,
        symbol=args.symbol,
        timeframe=args.timeframe,
        architectures=architectures,
    )
    for key, cell in stored.items():
        log(f"stored artifact [{key}]: {cell}")

    validated_params = load_validated_params(
        report_dir=report_dir,
        symbol=args.symbol,
        timeframe=args.timeframe,
        architectures=architectures,
    )
    for key in architectures:
        if key in validated_params:
            log(f"validated params [{key}] (fixed probe): {validated_params[key]}")
        else:
            log(
                f"validated params [{key}]: NOT RECORDED in the original export — "
                f"fixed probe will use the baseline re-run's winner"
            )

    # Warm Numba before any ProcessPoolExecutor spawns.
    from engine.backtest.exits import warmup_numba_compilers

    warmup_numba_compilers()

    t0 = time.perf_counter()
    results = run_shift_validation(
        df,
        architectures,
        symbol=args.symbol,
        timeframe=args.timeframe,
        wf_split=float(args.wf_split),
        n_folds=int(args.n_folds),
        top=int(args.top),
        stage_top=int(args.stage_top),
        n_jobs=int(args.n_jobs),
        initial_balance=float(args.initial_balance),
        fee_pct=float(args.fee_pct),
        slippage_pct=float(args.slippage_pct),
        risk_per_trade_pct=float(args.risk_per_trade),
        probe_shift=int(args.probe_shift),
        stored_artifacts=stored,
        fixed_params=validated_params,
        log=log,
    )
    elapsed = time.perf_counter() - t0
    log(f"\ntotal runtime: {elapsed:.1f}s")

    stem = f"shift_validation_{args.symbol.replace('/', '_')}_{args.timeframe}"
    payload = {
        "methodology": (
            "Paired walk-forward optimization on one frame: baseline "
            "feature_shift=0 vs shifted feature_shift=%d. Every derived input "
            "(ATR, ADX, Donchian bands, EMA-200 direction, ATR volatility "
            "percentile, regime mask) is delayed; raw OHLCV is not."
            % int(args.probe_shift)
        ),
        "symbol": args.symbol,
        "timeframe": args.timeframe,
        "window": {
            "start": str(ts.iloc[0]),
            "end": str(ts.iloc[-1]),
            "bars": int(len(df)),
            "requested_start": args.start,
            "requested_end": args.end,
            "requested_bars": args.bars,
        },
        "wfo_config": {
            "wf_split": float(args.wf_split),
            "n_folds": int(args.n_folds),
            "stage_top": int(args.stage_top),
            "top": int(args.top),
            "initial_balance": float(args.initial_balance),
            "fee_pct": float(args.fee_pct),
            "slippage_pct": float(args.slippage_pct),
            "risk_per_trade_pct": float(args.risk_per_trade),
            "probe_shift": int(args.probe_shift),
        },
        "runtime_seconds": round(elapsed, 1),
        "results": [r.as_dict() for r in results],
        "verdicts": {r.architecture: r.verdict for r in results},
    }

    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"
    md_path = out_dir / f"{stem}.md"

    def _jsonable(value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value

    json_path.write_text(
        json.dumps(payload, indent=2, default=_jsonable) + "\n", encoding="utf-8"
    )
    write_csv(csv_path, results)
    md_path.write_text(
        format_shift_report(results, probe_shift=int(args.probe_shift)) + "\n",
        encoding="utf-8",
    )

    log(f"wrote {json_path}")
    log(f"wrote {csv_path}")
    log(f"wrote {md_path}")
    log("")
    for res in results:
        log(f"VERDICT {res.arm} ({res.architecture}): {res.verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
