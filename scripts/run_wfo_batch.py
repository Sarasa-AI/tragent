#!/usr/bin/env python3
"""
Batch WFO runner for multiple symbols on 4h timeframe.

Runs the exact same WFO pipeline (Architecture C & D) with:
- Data fetching/validation (Binance Vision primary, CCXT fallback)
- Quality checks (gaps, duplicates, price sanity, volume anomalies)
- Walk-forward optimization for architectures C & D
- Shift validation (leakage check) for architectures C & D
- Consolidated reporting

Does NOT modify WFO gate logic, thresholds, or acceptance criteria.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.config import get_symbol_config  # noqa: E402
from data.fetchers.binance_vision_fetcher import BinanceVisionFetcher  # noqa: E402
from data.quality_checks import QualityReport, run_all_checks  # noqa: E402
from data.schema import normalize_ohlcv  # noqa: E402
from data.storage.parquet_store import ParquetStore  # noqa: E402
from engine.feature_shift import LEAKAGE_PROBE_SHIFT, NO_SHIFT  # noqa: E402
from engine.optimize import (  # noqa: E402
    ARCHITECTURE_ARM_LETTER,
    ARCHITECTURE_LABELS,
    DEFAULT_N_FOLDS,
    DEFAULT_STAGE_TOP,
    DEFAULT_WF_SPLIT,
    MIN_OOS_TRADES,
    MAX_OOS_DRAWDOWN_PCT,
    MIN_STABILITY_FRAC,
    DonchianAtrParamSet,
    compare_architectures,
    walk_forward_optimize,
)
from engine.validation import run_shift_validation  # noqa: E402
from engine.validation.leakage import NO_CLEAR_LEAKAGE  # noqa: E402

# Default symbols to run (can be overridden via CLI)
# Current 4h validation universe. Additional liquid Binance pairs must be
# supplied explicitly with --symbols and earn their own WFO/shift result.
DEFAULT_SYMBOLS = ["BTC/USDT", "ETH/USDT"]
TIMEFRAME = "4h"
DAYS = 3000
MIN_BARS = 10000
LEAKAGE_EFF_THRESHOLD = 1.0

# Portfolio-expansion status labels. These *classify* the outcome of the
# unchanged gate + shift machinery; they do not participate in any pass/fail
# decision and cannot make a failing combination pass.
STATUS_VALIDATED = "VALIDATED"
STATUS_REJECTED = "REJECTED"
STATUS_NEEDS_REVIEW = "NEEDS_REVIEW"

# Architectures to run (C & D only per task)
TARGET_ARCHITECTURES = ("regime_chandelier", "regime_partial_tp")

# Gate thresholds (copied from optimize.py for reporting)
GATE_MIN_OOS_TRADES = MIN_OOS_TRADES
GATE_MAX_OOS_DD = MAX_OOS_DRAWDOWN_PCT
GATE_MIN_STABILITY = MIN_STABILITY_FRAC


@dataclass
class SymbolResult:
    """Results for a single symbol across architectures."""
    symbol: str
    architecture: str
    arm: str
    gate_pass: bool
    n_oos_trades: int
    win_rate: float
    expectancy_r: float
    max_drawdown_pct: float
    profit_factor: float
    wfo_efficiency: float
    stability_frac: float
    leakage_flag: str | None
    gate_failure_reasons: list[str]
    shift_verdict: str | None = None
    shift_rationale: str | None = None
    fixed_probe_verdict: str | None = None
    fixed_probe_rationale: str | None = None
    reopt_verdict: str | None = None
    reopt_rationale: str | None = None
    data_quality: str = "OK"
    data_quality_details: str = ""
    params: dict[str, Any] | None = None
    status: str = ""
    status_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BatchSummary:
    """Consolidated batch results."""
    timestamp: str
    symbols: list[str]
    timeframe: str
    total_symbols: int
    successful_symbols: int
    skipped_symbols: int
    results: list[SymbolResult]
    
    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([r.to_dict() for r in self.results])
    
    def to_markdown(self) -> str:
        df = self.to_dataframe()
        # Simple markdown table without tabulate dependency
        if df.empty:
            return "(no results)"
        
        cols = list(df.columns)
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows = []
        for _, row in df.iterrows():
            row_str = "| " + " | ".join(str(row[c]) for c in cols) + " |"
            rows.append(row_str)
        return "\n".join([header, sep] + rows)


def _log(log_path: Path, msg: str) -> None:
    line = msg if msg.endswith("\n") else msg + "\n"
    print(msg, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line)


def _gate_from_metrics(
    *,
    n: int | None,
    er: float | None,
    mdd: float | None,
    stability_frac: float | None,
    known_pass: bool | None = None,
) -> tuple[str, list[str]]:
    """Evaluate WFO gates, returning (gate_result, failure_reasons)."""
    reasons = []
    if known_pass is True:
        return "PASS", reasons
    if known_pass is False:
        return "FAIL", ["known_fail"]
    if n is None or er is None or mdd is None:
        return "FAIL", ["missing_metrics"]
    if n < GATE_MIN_OOS_TRADES:
        reasons.append(f"n_trades={n} < {GATE_MIN_OOS_TRADES}")
    if not (er > 0.0):
        reasons.append(f"expectancy_r={er:.4f} <= 0")
    if mdd > GATE_MAX_OOS_DD:
        reasons.append(f"max_dd={mdd:.2f}% > {GATE_MAX_OOS_DD}%")
    if stability_frac is not None and math.isfinite(stability_frac):
        if stability_frac < GATE_MIN_STABILITY:
            reasons.append(f"stability_frac={stability_frac:.2f} < {GATE_MIN_STABILITY}")
    if reasons:
        return "FAIL", reasons
    return "PASS", []


def _leakage_flag(wfo_eff: float | None) -> str | None:
    if wfo_eff is None or not math.isfinite(wfo_eff):
        return None
    if wfo_eff > LEAKAGE_EFF_THRESHOLD:
        return "LEAKAGE_SUSPECT"
    return None


def classify_status(
    *,
    gate_pass: str,
    leakage_flag: str | None,
    fixed_probe_verdict: str | None,
    shift_verdict: str | None,
) -> tuple[str, list[str]]:
    """Label an already-decided outcome as VALIDATED / REJECTED / NEEDS_REVIEW.

    This is pure classification over signals the unchanged gate and shift
    machinery already produced. It cannot promote a failing combination, and it
    deliberately errs toward ``NEEDS_REVIEW``: a combination is validated only
    when the ordinary gate passes *and* both independent leakage signals — the
    WFO-efficiency heuristic and the fixed-parameter shift probe — are clean.

    Quarantine-first policy: a gate pass that is flagged by *either* leakage
    signal is never reported as validated, and missing shift evidence is
    treated as unproven rather than clean.
    """
    reasons: list[str] = []

    if gate_pass != "PASS":
        return STATUS_REJECTED, ["ordinary WFO gate did not pass"]

    if leakage_flag:
        reasons.append(f"WFO-efficiency heuristic flagged {leakage_flag}")
    if fixed_probe_verdict is None:
        reasons.append("fixed-parameter shift probe produced no verdict")
    elif fixed_probe_verdict != NO_CLEAR_LEAKAGE:
        reasons.append(f"fixed-parameter shift probe returned {fixed_probe_verdict}")
    if shift_verdict is None:
        reasons.append("combined shift verdict missing")
    elif shift_verdict != NO_CLEAR_LEAKAGE:
        reasons.append(f"combined shift verdict returned {shift_verdict}")

    if reasons:
        return STATUS_NEEDS_REVIEW, reasons
    return STATUS_VALIDATED, []


def load_cached_data(
    symbol: str,
    timeframe: str,
    parquet_dir: Path,
    log_path: Path,
) -> pd.DataFrame | None:
    """Load data from cache (flat file or partitioned)."""
    store = ParquetStore(parquet_dir)
    flat_name = f"{symbol.replace('/', '')}_{timeframe}.parquet"
    flat_path = parquet_dir / flat_name
    
    # Check flat file first
    if flat_path.exists():
        df = pd.read_parquet(flat_path, engine="pyarrow")
        if len(df) >= MIN_BARS:
            _log(log_path, f"{symbol}: reusing flat cache {flat_path} ({len(df)} bars)")
            # Ensure partitioned path exists
            part = store._partition_path(symbol, timeframe) / "data.parquet"
            if not part.exists():
                store.save(df, symbol, timeframe)
                _log(log_path, f"  wrote partitioned cache {part}")
            return df
    
    # Check partitioned path
    part_path = store._partition_path(symbol, timeframe) / "data.parquet"
    if part_path.exists():
        df = pd.read_parquet(part_path, engine="pyarrow")
        if len(df) >= MIN_BARS:
            _log(log_path, f"{symbol}: reusing partitioned cache {part_path} ({len(df)} bars)")
            # Also save flat for future
            df.to_parquet(flat_path, engine="pyarrow", index=False)
            _log(log_path, f"  wrote flat cache {flat_path}")
            return df
    
    return None


def fetch_symbol_data(
    symbol: str,
    timeframe: str,
    days: int,
    parquet_dir: Path,
    log_path: Path,
    force_refresh: bool = False,
) -> pd.DataFrame | None:
    """Fetch OHLCV data for a symbol, with Binance Vision primary + CCXT fallback."""
    # First try cache
    if not force_refresh:
        df = load_cached_data(symbol, timeframe, parquet_dir, log_path)
        if df is not None:
            return df
    
    _log(log_path, f"\n=== Fetching {symbol} {timeframe} ({days}d) ===")
    
    # Try Binance Vision first (no API key, more reliable)
    try:
        config = get_symbol_config(symbol)
        if config.get("source") == "binance_vision":
            fetcher = BinanceVisionFetcher(cache_dir=parquet_dir / "cache" / "binance_vision")
            end_date = date.today()
            start_date = end_date - timedelta(days=days)
            df = fetcher.fetch(symbol, timeframe, start_date, end_date)
            if not df.empty and len(df) >= MIN_BARS:
                df = df.reset_index(drop=True)
                # Save flat + partitioned
                parquet_dir.mkdir(parents=True, exist_ok=True)
                flat_name = f"{symbol.replace('/', '')}_{timeframe}.parquet"
                flat_path = parquet_dir / flat_name
                df.to_parquet(flat_path, engine="pyarrow", index=False)
                store = ParquetStore(parquet_dir)
                store.save(df, symbol, timeframe)
                _log(log_path, f"{symbol}: Binance Vision fetch OK ({len(df)} bars)")
                return df
            else:
                _log(log_path, f"{symbol}: Binance Vision returned insufficient data ({len(df)} bars)")
    except Exception as e:
        _log(log_path, f"{symbol}: Binance Vision fetch failed: {e}")
    
    # Fallback to CCXT
    try:
        from engine.cli import _fetch_ohlcv_ccxt
        df = _fetch_ohlcv_ccxt(symbol, timeframe, days)
        if len(df) >= MIN_BARS:
            parquet_dir.mkdir(parents=True, exist_ok=True)
            flat_name = f"{symbol.replace('/', '')}_{timeframe}.parquet"
            flat_path = parquet_dir / flat_name
            df.to_parquet(flat_path, engine="pyarrow", index=False)
            store = ParquetStore(parquet_dir)
            store.save(df, symbol, timeframe)
            _log(log_path, f"{symbol}: CCXT fetch OK ({len(df)} bars)")
            return df
        else:
            _log(log_path, f"{symbol}: CCXT returned insufficient data ({len(df)} bars)")
    except Exception as e:
        _log(log_path, f"{symbol}: CCXT fetch failed: {e}")
    
    return None


def validate_data_quality(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    log_path: Path,
) -> tuple[bool, str, str]:
    """Run data quality checks. Returns (pass, summary, details)."""
    report: QualityReport = run_all_checks(df, timeframe)
    
    details_parts = []
    if report.gaps:
        max_gap = max(g.gap_hours for g in report.gaps)
        details_parts.append(f"gaps={len(report.gaps)} (max {max_gap:.1f}h)")
    if report.duplicates:
        details_parts.append(f"duplicates={len(report.duplicates)}")
    if report.volume_anomalies:
        details_parts.append(f"volume_anomalies={len(report.volume_anomalies)}")
    if report.price_sanity_failures:
        details_parts.append(f"price_sanity_failures={len(report.price_sanity_failures)}")
    
    details = "; ".join(details_parts) if details_parts else "clean"
    
    # Fail if there are price sanity failures or significant gaps (>48h for historical crypto)
    # Crypto exchanges had maintenance windows; 48h is a reasonable threshold
    MAX_ACCEPTABLE_GAP_HOURS = 48.0
    has_critical_issues = (
        report.has_price_sanity_failures or
        any(g.gap_hours > MAX_ACCEPTABLE_GAP_HOURS for g in report.gaps)
    )
    
    if has_critical_issues:
        _log(log_path, f"{symbol}: DATA QUALITY FAIL - {details}")
        return False, "FAIL", details
    
    _log(log_path, f"{symbol}: data quality OK - {details}")
    return True, "OK", details


def run_wfo_for_symbol(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    report_dir: Path,
    log_path: Path,
    n_jobs: int = 4,
) -> dict[str, list]:
    """Run WFO for target architectures (C & D). Returns dict of architecture -> candidates."""
    _log(log_path, f"\n--- Running WFO for {symbol} ({timeframe}) ---")
    
    summary_df, by_arch = compare_architectures(
        df,
        wf_split=DEFAULT_WF_SPLIT,
        n_folds=DEFAULT_N_FOLDS,
        top=5,
        n_jobs=n_jobs,
        stage_top=DEFAULT_STAGE_TOP,
        architectures=list(TARGET_ARCHITECTURES),
    )
    
    # Save per-symbol comparative summary
    stem = f"{symbol.replace('/', '_')}_{timeframe}"
    summary_path = report_dir / f"wfo_comparative_summary_{stem}.csv"
    summary_df.to_csv(summary_path, index=False)
    _log(log_path, f"  saved {summary_path}")
    
    return by_arch


def run_shift_validation_for_symbol(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    report_dir: Path,
    log_path: Path,
    n_jobs: int = 4,
) -> dict[str, dict]:
    """Run shift validation for target architectures. Returns dict of arch -> validation result."""
    _log(log_path, f"\n--- Running Shift Validation for {symbol} ({timeframe}) ---")
    
    # Warm numba compilers first (critical for macOS deadlock prevention)
    from engine.backtest.exits import warmup_numba_compilers
    warmup_numba_compilers()
    
    results = run_shift_validation(
        df,
        TARGET_ARCHITECTURES,
        symbol=symbol,
        timeframe=timeframe,
        wf_split=DEFAULT_WF_SPLIT,
        n_folds=DEFAULT_N_FOLDS,
        top=5,
        stage_top=DEFAULT_STAGE_TOP,
        n_jobs=n_jobs,
        initial_balance=10000.0,
        fee_pct=0.00075,
        slippage_pct=0.0005,
        risk_per_trade_pct=1.0,
        probe_shift=LEAKAGE_PROBE_SHIFT,
        stored_artifacts={},
        fixed_params={},
        log=lambda msg: _log(log_path, f"  [shift] {msg}"),
    )
    
    # Save shift validation results
    stem = f"shift_validation_{symbol.replace('/', '_')}_{timeframe}"
    out_dir = report_dir / "shift_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert results to serializable format
    shift_results = {}
    for res in results:
        shift_results[res.architecture] = {
            "verdict": res.verdict,
            "rationale": res.rationale,
            "fixed_probe": {
                "verdict": res.fixed_probe.verdict if res.fixed_probe else None,
                "rationale": res.fixed_probe.rationale if res.fixed_probe else None,
            } if res.fixed_probe else None,
            "reoptimized_verdict": res.reoptimized_verdict,
            "reoptimized_rationale": res.reoptimized_rationale,
            "deltas": [
                {
                    "metric": d.metric,
                    "original": d.original,
                    "shifted": d.shifted,
                    "absolute": d.absolute,
                    "percent": d.percent,
                }
                for d in res.deltas
            ] if res.deltas else [],
        }
    
    # Save JSON
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(shift_results, indent=2, default=str) + "\n")
    _log(log_path, f"  saved {json_path}")
    
    return shift_results


def process_symbol(
    symbol: str,
    timeframe: str,
    days: int,
    parquet_dir: Path,
    report_dir: Path,
    log_path: Path,
    n_jobs: int,
    force_refresh: bool = False,
) -> list[SymbolResult] | None:
    """Process a single symbol end-to-end. Returns list of SymbolResult or None if skipped."""
    _log(log_path, f"\n{'='*60}")
    _log(log_path, f"PROCESSING {symbol} ({timeframe})")
    _log(log_path, f"{'='*60}")
    
    # Step 1: Fetch/load data
    df = fetch_symbol_data(symbol, timeframe, days, parquet_dir, log_path, force_refresh)
    if df is None:
        _log(log_path, f"{symbol}: SKIPPED - failed to fetch sufficient data")
        return None
    
    # Step 2: Data quality validation
    quality_pass, quality_status, quality_details = validate_data_quality(
        df, symbol, timeframe, log_path
    )
    if not quality_pass:
        _log(log_path, f"{symbol}: SKIPPED - data quality failed: {quality_details}")
        return [
            SymbolResult(
                symbol=symbol,
                architecture="",
                arm="",
                gate_pass=False,
                n_oos_trades=0,
                win_rate=0.0,
                expectancy_r=0.0,
                max_drawdown_pct=0.0,
                profit_factor=0.0,
                wfo_efficiency=0.0,
                stability_frac=0.0,
                leakage_flag=None,
                gate_failure_reasons=["DATA_QUALITY_FAIL"],
                data_quality=quality_status,
                data_quality_details=quality_details,
                status=STATUS_REJECTED,
                status_reasons=[f"data quality failed: {quality_details}"],
            )
        ]
    
    # Step 3: Run WFO for architectures C & D
    by_arch = run_wfo_for_symbol(df, symbol, timeframe, report_dir, log_path, n_jobs)
    
    # Step 4: Run shift validation
    # A shift-probe failure must never silently upgrade a combination: on error
    # the evidence is simply absent, and classify_status treats absent shift
    # evidence as NEEDS_REVIEW rather than clean.
    try:
        shift_results = run_shift_validation_for_symbol(
            df, symbol, timeframe, report_dir, log_path, n_jobs
        )
    except Exception as exc:  # noqa: BLE001 - degrade to "unproven", never to "clean"
        _log(log_path, f"{symbol}: shift validation FAILED ({type(exc).__name__}: {exc})")
        _log(log_path, f"{symbol}: combinations will be reported without shift evidence")
        shift_results = {}
    
    # Step 5: Build results per architecture
    results = []
    for arch_key in TARGET_ARCHITECTURES:
        cands = by_arch.get(arch_key, [])
        arm = ARCHITECTURE_ARM_LETTER[arch_key]
        label = ARCHITECTURE_LABELS[arch_key]
        
        if not cands:
            no_cand_shift = shift_results.get(arch_key, {})
            no_cand_fixed = no_cand_shift.get("fixed_probe") or {}
            results.append(SymbolResult(
                symbol=symbol,
                architecture=label,
                arm=arm,
                gate_pass=False,
                n_oos_trades=0,
                win_rate=0.0,
                expectancy_r=0.0,
                max_drawdown_pct=0.0,
                profit_factor=0.0,
                wfo_efficiency=0.0,
                stability_frac=0.0,
                leakage_flag=None,
                gate_failure_reasons=["NO_CANDIDATES"],
                shift_verdict=no_cand_shift.get("verdict"),
                shift_rationale=no_cand_shift.get("rationale"),
                fixed_probe_verdict=no_cand_fixed.get("verdict"),
                fixed_probe_rationale=no_cand_fixed.get("rationale"),
                reopt_verdict=no_cand_shift.get("reoptimized_verdict"),
                reopt_rationale=no_cand_shift.get("reoptimized_rationale"),
                data_quality=quality_status,
                data_quality_details=quality_details,
                status=STATUS_REJECTED,
                status_reasons=["WFO produced no surviving candidates"],
            ))
            continue
        
        best = cands[0]
        m = best.test if best.test is not None else best.train
        
        er = float(m.expectancy_r)
        mdd = float(m.max_drawdown_pct)
        gate_pass, gate_reasons = _gate_from_metrics(
            n=m.n_trades,
            er=er,
            mdd=mdd,
            stability_frac=best.stability_frac,
        )
        leakage = _leakage_flag(best.wfo_efficiency)

        shift_info = shift_results.get(arch_key, {})
        fixed_probe = shift_info.get("fixed_probe") or {}
        status, status_reasons = classify_status(
            gate_pass=gate_pass,
            leakage_flag=leakage,
            fixed_probe_verdict=fixed_probe.get("verdict"),
            shift_verdict=shift_info.get("verdict"),
        )

        results.append(SymbolResult(
            symbol=symbol,
            architecture=label,
            arm=arm,
            gate_pass=gate_pass,
            n_oos_trades=m.n_trades,
            win_rate=float(m.win_rate),
            expectancy_r=er,
            max_drawdown_pct=mdd,
            profit_factor=float(m.profit_factor) if math.isfinite(m.profit_factor) else 0.0,
            wfo_efficiency=float(best.wfo_efficiency) if not math.isnan(best.wfo_efficiency) else 0.0,
            stability_frac=float(best.stability_frac),
            leakage_flag=leakage,
            gate_failure_reasons=gate_reasons,
            shift_verdict=shift_info.get("verdict"),
            shift_rationale=shift_info.get("rationale"),
            fixed_probe_verdict=fixed_probe.get("verdict"),
            fixed_probe_rationale=fixed_probe.get("rationale"),
            reopt_verdict=shift_info.get("reoptimized_verdict"),
            reopt_rationale=shift_info.get("reoptimized_rationale"),
            data_quality=quality_status,
            data_quality_details=quality_details,
            params=asdict(best.params),
            status=status,
            status_reasons=status_reasons,
        ))
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Batch WFO runner for multiple symbols")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=DEFAULT_SYMBOLS,
        help="Symbols to process (e.g., BTC/USDT BNB/USDT)",
    )
    parser.add_argument(
        "--timeframe",
        default=TIMEFRAME,
        help=f"Timeframe (default: {TIMEFRAME})",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DAYS,
        help=f"Days of history to fetch (default: {DAYS})",
    )
    parser.add_argument(
        "--parquet-dir",
        default="data/parquet",
        help="Parquet storage directory",
    )
    parser.add_argument(
        "--report-dir",
        default="reports",
        help="Report output directory",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=4,
        help="Parallel workers for WFO (default: 4)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Force re-fetch data even if cached",
    )
    parser.add_argument(
        "--skip-wfo",
        action="store_true",
        help="Skip WFO and shift validation, only generate report from existing artifacts",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Custom log file path (default: reports/wfo_batch_<timestamp>.log)",
    )
    args = parser.parse_args()

    if args.timeframe != TIMEFRAME:
        parser.error(
            f"this validated batch pipeline is locked to {TIMEFRAME}; got "
            f"{args.timeframe!r}. A new timeframe requires a separate WFO "
            "architecture and is out of scope."
        )
    
    parquet_dir = Path(args.parquet_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = Path(args.log_file) if args.log_file else report_dir / f"wfo_batch_{timestamp}.log"
    log_path.write_text(f"# Batch WFO run {timestamp}\n", encoding="utf-8")
    
    _log(log_path, f"Starting batch WFO for symbols: {args.symbols}")
    _log(log_path, f"Timeframe: {args.timeframe}, Days: {args.days}")
    _log(log_path, f"Target architectures: {list(TARGET_ARCHITECTURES)}")
    _log(log_path, f"Parquet dir: {parquet_dir}")
    _log(log_path, f"Report dir: {report_dir}")
    _log(log_path, f"N jobs: {args.n_jobs}")
    
    # Warm numba once at the start (critical for macOS)
    from engine.backtest.exits import warmup_numba_compilers
    _log(log_path, "Warming Numba compilers...")
    warmup_numba_compilers()
    _log(log_path, "Numba warmup complete")
    
    all_results: list[SymbolResult] = []
    skipped: list[tuple[str, str]] = []
    
    for symbol in args.symbols:
        try:
            if args.skip_wfo:
                # Load from existing artifacts
                _log(log_path, f"\n--- Loading existing artifacts for {symbol} ---")
                # TODO: implement loading from existing reports
                _log(log_path, "  --skip-wfo not fully implemented yet")
                continue
            
            results = process_symbol(
                symbol=symbol,
                timeframe=args.timeframe,
                days=args.days,
                parquet_dir=parquet_dir,
                report_dir=report_dir,
                log_path=log_path,
                n_jobs=args.n_jobs,
                force_refresh=args.force_refresh,
            )
            
            if results is None:
                skipped.append((symbol, "fetch_failed"))
                continue
            
            # Check if all results are data quality failures
            if all(r.gate_failure_reasons == ["DATA_QUALITY_FAIL"] for r in results):
                skipped.append((symbol, "data_quality"))
                all_results.extend(results)  # Still include for reporting
            else:
                all_results.extend(results)
                
        except Exception as e:
            _log(log_path, f"ERROR processing {symbol}: {e}")
            import traceback
            traceback.print_exc(file=sys.stderr)
            skipped.append((symbol, f"error: {e}"))
    
    # Generate consolidated report
    summary = BatchSummary(
        timestamp=timestamp,
        symbols=args.symbols,
        timeframe=args.timeframe,
        total_symbols=len(args.symbols),
        successful_symbols=len([r for r in all_results if r.gate_failure_reasons != ["DATA_QUALITY_FAIL"]]),
        skipped_symbols=len(skipped),
        results=all_results,
    )
    
    # Save CSV
    csv_path = report_dir / f"wfo_batch_summary_{timestamp}.csv"
    summary.to_dataframe().to_csv(csv_path, index=False)
    _log(log_path, f"\nSaved CSV: {csv_path}")
    
    # Save JSON
    json_path = report_dir / f"wfo_batch_summary_{timestamp}.json"
    status_counts: dict[str, int] = {}
    for r in all_results:
        status_counts[r.status or "UNCLASSIFIED"] = (
            status_counts.get(r.status or "UNCLASSIFIED", 0) + 1
        )
    json_path.write_text(json.dumps({
        "timestamp": timestamp,
        "symbols": args.symbols,
        "timeframe": args.timeframe,
        "target_architectures": list(TARGET_ARCHITECTURES),
        "gate_thresholds": {
            "min_oos_trades": GATE_MIN_OOS_TRADES,
            "max_oos_drawdown_pct": GATE_MAX_OOS_DD,
            "min_stability_frac": GATE_MIN_STABILITY,
            "wfo_efficiency_leakage_threshold": LEAKAGE_EFF_THRESHOLD,
        },
        "status_counts": status_counts,
        "results": [r.to_dict() for r in all_results],
        "skipped": [{"symbol": s, "reason": r} for s, r in skipped],
    }, indent=2, default=str) + "\n")
    _log(log_path, f"Saved JSON: {json_path}")
    
    # Save Markdown
    md_path = report_dir / f"wfo_batch_summary_{timestamp}.md"
    md_path.write_text(f"# Batch WFO Summary ({timestamp})\n\n" + summary.to_markdown() + "\n")
    _log(log_path, f"Saved Markdown: {md_path}")
    
    # Print summary to console
    print("\n" + "="*80)
    print("BATCH WFO SUMMARY")
    print("="*80)
    print(summary.to_markdown())
    print(f"\nSkipped symbols: {skipped}")
    print(f"\nReports saved to: {report_dir}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
