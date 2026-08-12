#!/usr/bin/env python3
"""
Multisymbol WFO architecture comparison.

Fetches ETH/SOL via CCXT (caches flat + partitioned parquet), attempts real-only
XAU/EUR (omit if unavailable), runs identical arch-compare WFO per acquired
symbol, consolidates with existing BTC results, and flags WFO_eff > 1 as
LEAKAGE_SUSPECT. Does not re-run BTC. Does not execute leakage audits.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.storage.parquet_store import ParquetStore  # noqa: E402
from engine.optimize import (  # noqa: E402
    ARCHITECTURE_ARM_LETTER,
    ARCHITECTURE_LABELS,
    MAX_OOS_DRAWDOWN_PCT,
    MIN_OOS_TRADES,
    MIN_STABILITY_FRAC,
)

MIN_BARS = 10_000
DAYS = 3000
TIMEFRAME = "4h"
LEAKAGE_EFF_THRESHOLD = 1.0

ARM_KEYS = list(ARCHITECTURE_ARM_LETTER.keys())
ARM_LETTERS = ["a", "b", "c", "d"]

# Display labels for consolidated columns
SYMBOL_DISPLAY = {
    "BTC/USDT": "BTC",
    "ETH/USDT": "ETH",
    "SOL/USDT": "SOL",
    "XAU/USD": "XAU",
    "EUR/USD": "EUR",
}

CRYPTO_SYMBOLS = [
    {
        "symbol": "ETH/USDT",
        "flat_name": "ETHUSDT_4h.parquet",
        "cli_symbol": "ETH/USDT",
    },
    {
        "symbol": "SOL/USDT",
        "flat_name": "SOLUSDT_4h.parquet",
        "cli_symbol": "SOL/USDT",
    },
]

FX_SYMBOLS = [
    {
        "symbol": "XAU/USD",
        "flat_name": "XAU_4h.parquet",
        "yaml_symbol": "XAUUSD",
        "cli_symbol": "XAU/USD",
        "partition_symbol": "XAU/USD",
    },
    {
        "symbol": "EUR/USD",
        "flat_name": "EURUSD_4h.parquet",
        "yaml_symbol": "EURUSD",
        "cli_symbol": "EUR/USD",
        "partition_symbol": "EUR/USD",
    },
]


def _log(log_path: Path, msg: str) -> None:
    line = msg if msg.endswith("\n") else msg + "\n"
    print(msg, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line)


def _er_mdd_ratio(er: float, mdd: float) -> float | None:
    if mdd is None or not math.isfinite(mdd) or mdd <= 0:
        return None
    if er is None or not math.isfinite(er):
        return None
    return float(er / mdd)


def _gate_from_metrics(
    *,
    n: int | None,
    er: float | None,
    mdd: float | None,
    stability_frac: float | None,
    known_pass: bool | None = None,
) -> str:
    if known_pass is True:
        return "PASS"
    if known_pass is False:
        return "FAIL"
    if n is None or er is None or mdd is None:
        return "FAIL"
    if n < MIN_OOS_TRADES:
        return "FAIL"
    if not (er > 0.0):
        return "FAIL"
    if mdd > MAX_OOS_DRAWDOWN_PCT:
        return "FAIL"
    if stability_frac is not None and math.isfinite(stability_frac):
        if stability_frac < MIN_STABILITY_FRAC:
            return "FAIL"
    return "PASS"


def _leakage_flag(wfo_eff: float | None) -> str | None:
    if wfo_eff is None or not math.isfinite(wfo_eff):
        return None
    if wfo_eff > LEAKAGE_EFF_THRESHOLD:
        return "LEAKAGE_SUSPECT"
    return None


def _arm_letter_from_label(architecture: str) -> str:
    for key, label in ARCHITECTURE_LABELS.items():
        if architecture == label or architecture.startswith(label[:2]):
            return ARCHITECTURE_ARM_LETTER[key]
    # Fallback: leading "a)" / "b)" etc.
    for letter in ARM_LETTERS:
        if architecture.strip().lower().startswith(f"{letter})") or architecture.strip().startswith(
            f"{letter}) "
        ):
            return letter
    raise ValueError(f"Cannot map architecture label to arm: {architecture!r}")


def fetch_and_cache_crypto(
    *,
    cli_symbol: str,
    flat_name: str,
    parquet_dir: Path,
    log_path: Path,
) -> pd.DataFrame:
    from engine.cli import _fetch_ohlcv_ccxt

    parquet_dir.mkdir(parents=True, exist_ok=True)
    flat_path = parquet_dir / flat_name
    store = ParquetStore(parquet_dir)

    if flat_path.exists():
        df = pd.read_parquet(flat_path, engine="pyarrow")
        if len(df) >= MIN_BARS:
            _log(
                log_path,
                f"{cli_symbol}: reusing flat cache {flat_path} ({len(df)} bars)",
            )
            # Ensure partitioned path exists for CLI loader.
            part = store._partition_path(cli_symbol, TIMEFRAME) / "data.parquet"
            if not part.exists():
                store.save(df, cli_symbol, TIMEFRAME)
                _log(log_path, f"wrote partitioned cache {part}")
            return df

    _log(log_path, f"\n=== Fetching {cli_symbol} {TIMEFRAME} via CCXT ({DAYS}d) ===")
    df = _fetch_ohlcv_ccxt(cli_symbol, TIMEFRAME, DAYS)
    n = len(df)
    _log(log_path, f"{cli_symbol}: fetched {n} bars")
    if n < MIN_BARS:
        raise RuntimeError(
            f"{cli_symbol}: bar count {n} < {MIN_BARS}; aborting symbol (insufficient history)"
        )

    df.to_parquet(flat_path, index=False, engine="pyarrow")
    _log(log_path, f"wrote flat cache {flat_path}")

    part_path = store.save(df, cli_symbol, TIMEFRAME)
    _log(log_path, f"wrote partitioned cache {part_path}")
    return df


def try_load_fx_real(
    *,
    spec: dict[str, str],
    parquet_dir: Path,
    log_path: Path,
) -> pd.DataFrame | None:
    """Return real OHLCV or None if unavailable. Never synthesizes."""
    flat_path = parquet_dir / spec["flat_name"]
    if flat_path.exists():
        df = pd.read_parquet(flat_path, engine="pyarrow")
        if len(df) >= MIN_BARS:
            _log(log_path, f"{spec['symbol']}: loaded pre-cached flat {flat_path} ({len(df)} bars)")
            return df
        _log(
            log_path,
            f"{spec['symbol']}: flat cache exists but bars={len(df)} < {MIN_BARS}; ignoring",
        )

    # Partitioned ParquetStore paths (slash and yaml forms)
    store = ParquetStore(parquet_dir)
    for cand_sym in (spec["partition_symbol"], spec["yaml_symbol"], spec["cli_symbol"]):
        try:
            df = store.load(cand_sym, TIMEFRAME)
        except Exception:
            continue
        if not df.empty and len(df) >= MIN_BARS:
            _log(
                log_path,
                f"{spec['symbol']}: loaded partitioned parquet for {cand_sym!r} ({len(df)} bars)",
            )
            return df

    # Dukascopy skeleton (expected NotImplementedError)
    try:
        from data.fetchers.dukascopy_fetcher import DukascopyFetcher

        end = date.today()
        start = end - timedelta(days=DAYS)
        fetcher = DukascopyFetcher()
        df = fetcher.fetch(spec["yaml_symbol"], TIMEFRAME, start, end)
        if df is not None and not df.empty and len(df) >= MIN_BARS:
            flat_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(flat_path, index=False, engine="pyarrow")
            store.save(df, spec["cli_symbol"], TIMEFRAME)
            _log(log_path, f"{spec['symbol']}: Dukascopy fetch ok ({len(df)} bars)")
            return df
    except NotImplementedError as exc:
        _log(log_path, f"{spec['symbol']}: Dukascopy not implemented ({exc})")
    except Exception as exc:
        _log(log_path, f"{spec['symbol']}: Dukascopy/other real fetch failed ({exc})")

    _log(log_path, f"{spec['symbol']}: OMITTED — real data unavailable")
    return None


def run_wfo_for_symbol(
    *,
    cli_symbol: str,
    parquet_dir: Path,
    report_dir: Path,
    log_path: Path,
    python_bin: str,
    n_jobs: int = 4,
) -> float:
    """Run identical BTC CLI flags; return wall-clock seconds."""
    cmd = [
        python_bin,
        "-u",
        "-m",
        "engine.cli",
        "optimize",
        "--strategy",
        "donchian_atr",
        "--symbol",
        cli_symbol,
        "--timeframe",
        TIMEFRAME,
        "--days",
        str(DAYS),
        "--wf-split",
        "0.6",
        "--n-folds",
        "5",
        "--stage-top",
        "200",
        "--top",
        "10",
        "--n-jobs",
        str(n_jobs),
        "--compare-architectures",
        "--report-dir",
        str(report_dir),
        "--parquet-dir",
        str(parquet_dir),
    ]
    _log(log_path, f"\n=== WFO arch-compare: {cli_symbol} ===")
    _log(log_path, "CMD: " + " ".join(cmd))
    t0 = time.perf_counter()
    # Stream stdout/stderr to log to avoid pipe-buffer deadlock with capture_output.
    with log_path.open("a", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            logf.write(line)
            logf.flush()
        rc = proc.wait()
    elapsed = time.perf_counter() - t0
    _log(log_path, f"RUNTIME {cli_symbol}: {elapsed:.1f}s (exit={rc})")
    if rc != 0:
        raise RuntimeError(f"WFO failed for {cli_symbol} with exit {rc}")
    return elapsed


def ensure_btc_comparative_snapshot(report_dir: Path, log_path: Path) -> Path:
    """
    Preserve BTC best-per-arm comparative CSV under a symbol-scoped name.

    Per-symbol WFO overwrites the shared ``wfo_comparative_summary.csv``; without
    this snapshot, consolidation would pick up ETH/SOL metrics as BTC.
    """
    scoped = report_dir / "wfo_comparative_summary_BTC_USDT_4h.csv"
    shared = report_dir / "wfo_comparative_summary.csv"
    if scoped.exists():
        return scoped
    if not shared.exists():
        raise FileNotFoundError(
            f"Missing BTC comparative summary (tried {scoped} and {shared})"
        )
    # Only snapshot if shared still looks like the original BTC 4-arm table.
    df = pd.read_csv(shared)
    if "architecture" not in df.columns or len(df) < 1:
        raise FileNotFoundError(
            f"Cannot snapshot BTC comparative from {shared}: unexpected schema"
        )
    scoped.write_text(shared.read_text(encoding="utf-8"), encoding="utf-8")
    _log(log_path, f"snapshotted BTC comparative → {scoped}")
    return scoped


def load_btc_arm_cells(report_dir: Path) -> dict[str, dict[str, Any]]:
    """Load best-per-arm BTC metrics from comparative summary (do not re-run)."""
    scoped = report_dir / "wfo_comparative_summary_BTC_USDT_4h.csv"
    shared = report_dir / "wfo_comparative_summary.csv"
    csv_path = scoped if scoped.exists() else shared
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing BTC comparative summary (tried {scoped} and {shared})"
        )
    df = pd.read_csv(csv_path)

    # Confirm chandelier ROBUST from arch-compare export pool
    arch_json = report_dir / "wfo_arch_compare_BTC_USDT_4h.json"
    chandelier_robust = False
    if arch_json.exists():
        payload = json.loads(arch_json.read_text(encoding="utf-8"))
        chandelier_robust = any(
            r.get("architecture") == "regime_chandelier" and r.get("flag") == "ROBUST"
            for r in payload
        )

    cells: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        arm = _arm_letter_from_label(str(row["architecture"]))
        er = float(row["expectancy_r"]) if pd.notna(row["expectancy_r"]) else None
        wr = float(row["win_rate"]) if pd.notna(row["win_rate"]) else None
        n = int(row["total_trades"]) if pd.notna(row["total_trades"]) else None
        mdd = float(row["max_drawdown_pct"]) if pd.notna(row["max_drawdown_pct"]) else None
        wfo_eff = float(row["wfo_efficiency"]) if pd.notna(row["wfo_efficiency"]) else None

        known_pass: bool | None = None
        if arm == "c" and chandelier_robust:
            known_pass = True
        elif arm in ("b", "d") and n is not None and n < MIN_OOS_TRADES:
            known_pass = False

        gate = _gate_from_metrics(
            n=n,
            er=er,
            mdd=mdd,
            stability_frac=None,  # not in legacy BTC comparative CSV
            known_pass=known_pass,
        )
        cells[arm] = {
            "expectancy_r": er,
            "win_rate": wr,
            "n": n,
            "max_drawdown_pct": mdd,
            "stability_frac": None,
            "gate": gate,
            "er_mdd_ratio": _er_mdd_ratio(er if er is not None else float("nan"), mdd if mdd is not None else float("nan")),
            "wfo_efficiency": wfo_eff,
            "leakage_flag": _leakage_flag(wfo_eff),
            "status": "ok",
            "omitted_reason": None,
            "fold_note": "aggregate (BTC not re-run)",
        }
    return cells


def load_symbol_arm_cells(report_dir: Path, cli_symbol: str) -> dict[str, dict[str, Any]]:
    stem = f"{cli_symbol.replace('/', '_')}_{TIMEFRAME}"
    scoped = report_dir / f"wfo_comparative_summary_{stem}.csv"
    fallback = report_dir / "wfo_comparative_summary.csv"
    path = scoped if scoped.exists() else fallback
    if not path.exists():
        raise FileNotFoundError(f"Missing comparative summary for {cli_symbol}: {scoped}")
    df = pd.read_csv(path)
    cells: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        if "arm" in df.columns and pd.notna(row.get("arm")):
            arm = str(row["arm"])
        else:
            arm = _arm_letter_from_label(str(row["architecture"]))
        er = float(row["expectancy_r"]) if pd.notna(row["expectancy_r"]) else None
        wr = float(row["win_rate"]) if pd.notna(row["win_rate"]) else None
        n = int(row["total_trades"]) if pd.notna(row["total_trades"]) else None
        mdd = float(row["max_drawdown_pct"]) if pd.notna(row["max_drawdown_pct"]) else None
        wfo_eff = float(row["wfo_efficiency"]) if pd.notna(row["wfo_efficiency"]) else None
        stab = None
        if "stability_frac" in df.columns and pd.notna(row.get("stability_frac")):
            stab = float(row["stability_frac"])
        gate_pass = None
        if "gate_pass" in df.columns and pd.notna(row.get("gate_pass")):
            gate_pass = bool(row["gate_pass"])
        er_mdd = None
        if "er_mdd_ratio" in df.columns and pd.notna(row.get("er_mdd_ratio")):
            er_mdd = float(row["er_mdd_ratio"])
        else:
            er_mdd = _er_mdd_ratio(
                er if er is not None else float("nan"),
                mdd if mdd is not None else float("nan"),
            )
        if gate_pass is True:
            gate = "PASS"
        elif gate_pass is False:
            gate = "FAIL"
        else:
            gate = _gate_from_metrics(n=n, er=er, mdd=mdd, stability_frac=stab)
        cells[arm] = {
            "expectancy_r": er,
            "win_rate": wr,
            "n": n,
            "max_drawdown_pct": mdd,
            "stability_frac": stab,
            "gate": gate,
            "er_mdd_ratio": er_mdd,
            "wfo_efficiency": wfo_eff,
            "leakage_flag": _leakage_flag(wfo_eff),
            "status": "ok",
            "omitted_reason": None,
            "fold_note": "aggregate OOS/IS",
        }
    return cells


def omitted_arm_cells(reason: str) -> dict[str, dict[str, Any]]:
    return {
        arm: {
            "expectancy_r": None,
            "win_rate": None,
            "n": None,
            "max_drawdown_pct": None,
            "stability_frac": None,
            "gate": "OMITTED",
            "er_mdd_ratio": None,
            "wfo_efficiency": None,
            "leakage_flag": None,
            "status": "OMITTED",
            "omitted_reason": reason,
            "fold_note": None,
        }
        for arm in ARM_LETTERS
    }


def build_consolidated(
    *,
    cells_by_symbol: dict[str, dict[str, dict[str, Any]]],
    omitted: dict[str, str],
    header_note: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    leakage_suspects: list[dict[str, Any]] = []
    for sym_disp, arms in cells_by_symbol.items():
        for arm, cell in arms.items():
            if cell.get("leakage_flag") == "LEAKAGE_SUSPECT":
                leakage_suspects.append(
                    {
                        "symbol": sym_disp,
                        "arm": arm,
                        "wfo_efficiency": cell.get("wfo_efficiency"),
                        "fold": cell.get("fold_note") or "aggregate OOS/IS",
                    }
                )

    matrix_er_gate: dict[str, dict[str, str]] = {arm: {} for arm in ARM_LETTERS}
    matrix_er_mdd: dict[str, dict[str, str]] = {arm: {} for arm in ARM_LETTERS}
    for sym_disp, arms in cells_by_symbol.items():
        for arm in ARM_LETTERS:
            cell = arms[arm]
            if cell.get("status") == "OMITTED":
                reason = cell.get("omitted_reason") or "omitted"
                matrix_er_gate[arm][sym_disp] = f"OMITTED ({reason})"
                matrix_er_mdd[arm][sym_disp] = f"OMITTED ({reason})"
            else:
                er = cell.get("expectancy_r")
                gate = cell.get("gate")
                leak = cell.get("leakage_flag")
                er_s = f"{er:.4f}" if er is not None else "nan"
                cell_s = f"{er_s} | gate={gate}"
                if leak:
                    cell_s += f" | {leak}"
                matrix_er_gate[arm][sym_disp] = cell_s
                ratio = cell.get("er_mdd_ratio")
                ratio_s = f"{ratio:.4f}" if ratio is not None else "nan"
                matrix_er_mdd[arm][sym_disp] = ratio_s

    payload = {
        "header_note": header_note,
        "omitted": omitted,
        "gates": {
            "n_OOS": MIN_OOS_TRADES,
            "E[R]>0": True,
            "expectancy_r_gt": 0.0,
            "MDD_pct_max": MAX_OOS_DRAWDOWN_PCT,
            "stability_frac_min": MIN_STABILITY_FRAC,
        },
        "cells": cells_by_symbol,
        "matrix_er_gate": matrix_er_gate,
        "matrix_er_mdd": matrix_er_mdd,
        "leakage_suspects": leakage_suspects,
    }

    rows: list[dict[str, Any]] = []
    for sym_disp, arms in cells_by_symbol.items():
        for arm in ARM_LETTERS:
            cell = arms[arm]
            rows.append(
                {
                    "arm": arm,
                    "symbol": sym_disp,
                    "expectancy_r": cell.get("expectancy_r"),
                    "win_rate": cell.get("win_rate"),
                    "n": cell.get("n"),
                    "max_drawdown_pct": cell.get("max_drawdown_pct"),
                    "gate": cell.get("gate"),
                    "er_mdd_ratio": cell.get("er_mdd_ratio"),
                    "wfo_efficiency": cell.get("wfo_efficiency"),
                    "leakage_flag": cell.get("leakage_flag"),
                    "status": cell.get("status"),
                    "omitted_reason": cell.get("omitted_reason"),
                    "stability_frac": cell.get("stability_frac"),
                }
            )
    return payload, pd.DataFrame(rows)


def append_leakage_log(log_path: Path, suspects: list[dict[str, Any]]) -> None:
    _log(log_path, "\n## LEAKAGE_SUSPECT cells — pending audit (item #2)")
    if not suspects:
        _log(log_path, "(none)")
        return
    for s in suspects:
        _log(
            log_path,
            f"- {s['symbol']} arm {s['arm']}: WFO_eff={s['wfo_efficiency']} fold={s['fold']}",
        )


def run_pytest(log_path: Path, python_bin: str) -> int:
    _log(log_path, "\n=== pytest tests/test_optimize.py ===")
    proc = subprocess.run(
        [python_bin, "-m", "pytest", "tests/test_optimize.py", "-v", "--tb=short"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(out)
        if not out.endswith("\n"):
            f.write("\n")
    print(out, end="" if out.endswith("\n") else "\n", flush=True)
    # Extract summary line like "N passed in Xs"
    summary_line = None
    for line in reversed(out.splitlines()):
        if "passed" in line or "failed" in line or "error" in line:
            if "====" in line or "passed" in line or "failed" in line:
                summary_line = line.strip()
                break
    if summary_line:
        _log(log_path, f"PYTEST_SUMMARY: {summary_line}")
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Multisymbol WFO arch-compare")
    parser.add_argument("--parquet-dir", default="data/parquet")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument(
        "--python",
        default=str(ROOT / ".venv" / "bin" / "python"),
        help="Python interpreter for WFO subprocess / pytest",
    )
    parser.add_argument(
        "--skip-wfo",
        action="store_true",
        help="Skip fetch/WFO; only consolidate + pytest (dev)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=4,
        help=(
            "Parallel workers for optimize CLI (default 4). "
            "Use -1 for auto (still hard-capped at MAX_OPTIMIZE_WORKERS=6)."
        ),
    )
    args = parser.parse_args()

    parquet_dir = Path(args.parquet_dir)
    if not parquet_dir.is_absolute():
        parquet_dir = ROOT / parquet_dir
    report_dir = Path(args.report_dir)
    if not report_dir.is_absolute():
        report_dir = ROOT / report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    log_path = report_dir / "wfo_run_multisymbol.log"
    log_path.write_text(
        f"# Multisymbol WFO arch-compare log\n# started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n",
        encoding="utf-8",
    )

    python_bin = args.python
    if not Path(python_bin).exists():
        python_bin = sys.executable

    omitted: dict[str, str] = {}
    acquired: list[dict[str, str]] = []
    aborted: dict[str, str] = {}

    # Preserve BTC comparative before any symbol WFO overwrites the shared CSV.
    try:
        ensure_btc_comparative_snapshot(report_dir, log_path)
    except FileNotFoundError as exc:
        _log(log_path, f"ERROR: {exc}")
        return 1

    if not args.skip_wfo:
        # --- STEP 1: crypto ---
        for spec in CRYPTO_SYMBOLS:
            try:
                fetch_and_cache_crypto(
                    cli_symbol=spec["cli_symbol"],
                    flat_name=spec["flat_name"],
                    parquet_dir=parquet_dir,
                    log_path=log_path,
                )
                acquired.append(spec)
            except Exception as exc:
                aborted[spec["symbol"]] = str(exc)
                _log(log_path, f"ERROR aborting {spec['symbol']}: {exc}")

        # --- STEP 1: FX/gold real only ---
        for spec in FX_SYMBOLS:
            df = try_load_fx_real(spec=spec, parquet_dir=parquet_dir, log_path=log_path)
            if df is None:
                omitted[spec["symbol"]] = "real data unavailable"
            else:
                if len(df) < MIN_BARS:
                    omitted[spec["symbol"]] = "real data unavailable"
                else:
                    acquired.append(spec)

        # Header note if both FX omitted
        fx_omitted = all(s["symbol"] in omitted for s in FX_SYMBOLS)
        if fx_omitted:
            _log(
                log_path,
                "\n*** NOTE: XAU/USD and EUR/USD OMITTED (real data unavailable). "
                "Proceeding with crypto symbols only. ***\n",
            )

        # --- STEP 2: WFO ---
        for spec in acquired:
            run_wfo_for_symbol(
                cli_symbol=spec["cli_symbol"],
                parquet_dir=parquet_dir,
                report_dir=report_dir,
                log_path=log_path,
                python_bin=python_bin,
                n_jobs=args.n_jobs,
            )
    else:
        _log(log_path, "--skip-wfo: using existing per-symbol artifacts")
        for spec in CRYPTO_SYMBOLS:
            stem = f"{spec['cli_symbol'].replace('/', '_')}_{TIMEFRAME}"
            if (report_dir / f"wfo_comparative_summary_{stem}.csv").exists():
                acquired.append(spec)
        for spec in FX_SYMBOLS:
            stem = f"{spec['cli_symbol'].replace('/', '_')}_{TIMEFRAME}"
            if (report_dir / f"wfo_comparative_summary_{stem}.csv").exists():
                acquired.append(spec)
            else:
                omitted[spec["symbol"]] = "real data unavailable"

    # --- STEP 5 then 3/4: pytest first, then write final artifacts ---
    pytest_rc = run_pytest(log_path, python_bin)
    if pytest_rc != 0:
        _log(log_path, "pytest FAILED — not writing wfo_arch_compare_multisymbol_summary.{json,csv}")
        return pytest_rc

    # --- STEP 3+4: consolidate (column order: BTC, ETH, SOL, XAU, EUR) ---
    cells_by_symbol: dict[str, dict[str, dict[str, Any]]] = {}
    acquired_by_disp = {
        SYMBOL_DISPLAY.get(s["symbol"], s["symbol"]): s for s in acquired
    }
    omitted_disp = {
        SYMBOL_DISPLAY.get(sym, sym): reason
        for sym, reason in {**omitted, **aborted}.items()
    }
    for disp in ("BTC", "ETH", "SOL", "XAU", "EUR"):
        if disp == "BTC":
            cells_by_symbol[disp] = load_btc_arm_cells(report_dir)
        elif disp in acquired_by_disp:
            cells_by_symbol[disp] = load_symbol_arm_cells(
                report_dir, acquired_by_disp[disp]["cli_symbol"]
            )
        elif disp in omitted_disp:
            cells_by_symbol[disp] = omitted_arm_cells(omitted_disp[disp])

    fx_both_omitted = all(
        SYMBOL_DISPLAY[s["symbol"]] in cells_by_symbol
        and cells_by_symbol[SYMBOL_DISPLAY[s["symbol"]]]["a"].get("status") == "OMITTED"
        for s in FX_SYMBOLS
    )
    header_note = (
        "XAU/USD and EUR/USD OMITTED (real data unavailable); consolidated on BTC+ETH+SOL only."
        if fx_both_omitted
        else "Multisymbol WFO arch-compare consolidated summary."
    )

    payload, long_df = build_consolidated(
        cells_by_symbol=cells_by_symbol,
        omitted={**omitted, **{k: v for k, v in aborted.items()}},
        header_note=header_note,
    )
    append_leakage_log(log_path, payload["leakage_suspects"])

    json_out = report_dir / "wfo_arch_compare_multisymbol_summary.json"
    csv_out = report_dir / "wfo_arch_compare_multisymbol_summary.csv"
    json_out.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    long_df.to_csv(csv_out, index=False)
    _log(log_path, f"\nwrote {json_out}")
    _log(log_path, f"wrote {csv_out}")
    _log(log_path, f"header_note: {header_note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
