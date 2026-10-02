#!/usr/bin/env python3
"""Offline WFO validation pipeline for the independent 15m architecture.

Structurally parallel to ``scripts/run_wfo_batch.py``, and deliberately a
*separate* script: it imports nothing from ``engine``, loads its own thresholds
object, and writes only under ``reports/15m/`` and ``data/15m/``.

Per symbol and architecture it runs:

1. data assembly and vectorized quality checks
2. the two-stage walk-forward optimization
3. the shift-validation leakage probe (fixed-parameter *and* re-optimized arms)
4. a transaction-cost sensitivity sweep on the winning configuration
5. status classification — VALIDATED / REJECTED / NEEDS_REVIEW

This is **offline validation only**. Nothing here starts, schedules, or writes to
a live or paper trading engine, on either timeframe. No gate threshold, leakage
threshold, or probe parameter is adjustable from the command line: a rejection is
a valid outcome and the way to get a pass is a better strategy, not a lower bar.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architectures_15m import TIMEFRAME  # noqa: E402
from architectures_15m.backtest import warmup_numba_15m  # noqa: E402
from architectures_15m.costs import (  # noqa: E402
    DEFAULT_COSTS,
    SENSITIVITY_MULTIPLIERS,
)
from architectures_15m.data_access import (  # noqa: E402
    DEFAULT_DAYS,
    MIN_BARS,
    SYMBOLS_15M,
    DataUnavailableError,
    load_15m,
)
from architectures_15m.features import LEAKAGE_PROBE_SHIFT, NO_SHIFT  # noqa: E402
from architectures_15m.leakage import run_shift_validation_15m  # noqa: E402
from architectures_15m.params import (  # noqa: E402
    ARCHITECTURE_ARM,
    ARCHITECTURES,
    EXIT_PARTIAL_TP,
    EXIT_TRAIL,
    grid_size,
)
from architectures_15m.paths import (  # noqa: E402
    REPORT_DIR,
    SHIFT_REPORT_DIR,
    WFO_REPORT_DIR,
    ensure_dirs,
)
from architectures_15m.quality import (  # noqa: E402
    QualityReport15m,
    describe_span,
    run_all_checks_15m,
)
from architectures_15m.thresholds import (  # noqa: E402
    DEFAULT_N_FOLDS,
    DEFAULT_STAGE_TOP,
    DEFAULT_WF_SPLIT,
    GATE,
    LEAKAGE,
    NO_CLEAR_LEAKAGE,
)
from architectures_15m.wfo import (  # noqa: E402
    Candidate15m,
    WfoRun15m,
    evaluate_fixed_params,
    walk_forward_optimize_15m,
)

#: Both 15m architectures. Named M15-1 / M15-2 rather than C / D — they are not
#: the 4h arms and must never be read as a continuation of that lettering.
TARGET_ARCHITECTURES = (EXIT_TRAIL, EXIT_PARTIAL_TP)

STATUS_VALIDATED = "VALIDATED"
STATUS_REJECTED = "REJECTED"
STATUS_NEEDS_REVIEW = "NEEDS_REVIEW"


@dataclass
class SymbolResult15m:
    """One (symbol, architecture) outcome."""

    symbol: str
    architecture: str
    arm: str
    gate_pass: str
    n_oos_trades: int
    win_rate: float
    expectancy_r: float
    max_drawdown_pct: float
    profit_factor: float
    wfo_efficiency: float
    stability_frac: float
    trades_per_day: float
    avg_bars_held: float
    partial_fill_rate: float
    leakage_flag: str | None
    gate_failure_reasons: list[str]
    shift_verdict: str | None = None
    shift_rationale: str | None = None
    fixed_probe_verdict: str | None = None
    fixed_probe_rationale: str | None = None
    reopt_verdict: str | None = None
    reopt_rationale: str | None = None
    cost_sensitivity: list[dict[str, Any]] = field(default_factory=list)
    selection_spread: dict[str, Any] | None = None
    data_quality: str = "OK"
    data_quality_details: str = ""
    params: dict[str, Any] | None = None
    status: str = ""
    status_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


#: Columns worth putting in a scannable table. The full record lives in the JSON.
_TABLE_COLUMNS = (
    "symbol",
    "arm",
    "architecture",
    "status",
    "gate_pass",
    "n_oos_trades",
    "trades_per_day",
    "expectancy_r",
    "win_rate",
    "profit_factor",
    "max_drawdown_pct",
    "stability_frac",
    "wfo_efficiency",
    "leakage_flag",
    "fixed_probe_verdict",
    "shift_verdict",
)


@dataclass
class BatchSummary15m:
    timestamp: str
    symbols: list[str]
    results: list[SymbolResult15m]
    skipped: list[tuple[str, str]]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([result.to_dict() for result in self.results])

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for result in self.results:
            key = result.status or "UNCLASSIFIED"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def to_markdown(self) -> str:
        frame = self.to_dataframe()
        if frame.empty:
            return "(no results)"
        columns = [column for column in _TABLE_COLUMNS if column in frame.columns]
        header = "| " + " | ".join(columns) + " |"
        separator = "| " + " | ".join(["---"] * len(columns)) + " |"
        rows = [
            "| " + " | ".join(_format_cell(row[column]) for column in columns) + " |"
            for _, row in frame.iterrows()
        ]
        return "\n".join([header, separator] + rows)


def _format_cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "inf" if value > 0 else "-inf"
        return f"{value:.4f}"
    return str(value)


def _log(log_path: Path, message: str) -> None:
    print(message, flush=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(message if message.endswith("\n") else message + "\n")


def _leakage_flag(wfo_efficiency: float | None) -> str | None:
    """WFO-efficiency heuristic — the first of the two independent signals."""
    if wfo_efficiency is None or not math.isfinite(wfo_efficiency):
        return None
    if wfo_efficiency > GATE.wfo_efficiency_leakage_threshold:
        return "LEAKAGE_SUSPECT"
    return None


def classify_status_15m(
    *,
    gate_pass: str,
    leakage_flag: str | None,
    fixed_probe_verdict: str | None,
    shift_verdict: str | None,
) -> tuple[str, list[str]]:
    """Label an already-decided outcome. Same policy as the 4h classifier.

    Pure classification over signals the gate and probe machinery already
    produced — it cannot promote a failing combination. A combination is
    VALIDATED only when the ordinary gate passes *and* both independent leakage
    signals are clean. Missing shift evidence is unproven, not clean.
    """
    if gate_pass != "PASS":
        return STATUS_REJECTED, ["ordinary WFO gate did not pass"]

    reasons: list[str] = []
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


def run_cost_sensitivity(
    df: pd.DataFrame,
    winner: Candidate15m,
    *,
    symbol: str,
    n_folds: int,
    train_frac: float,
    log: Any,
) -> list[dict[str, Any]]:
    """Re-evaluate the winning configuration under worse fills.

    Deliberately a fixed-parameter re-evaluation rather than a re-run of the
    search. Re-optimizing at 3x slippage would answer "can the optimizer find
    *something* that survives", which is not the question — the question is
    whether *this* configuration, the one that would be deployed, still has an
    edge when fills are worse than modelled. It is also a third of the compute.

    Slippage scales; the exchange fee does not, because a fee schedule is a
    published constant and inflating it would model a different venue.
    """
    rows: list[dict[str, Any]] = []
    for multiplier in SENSITIVITY_MULTIPLIERS:
        costs = DEFAULT_COSTS.with_multiplier(multiplier)
        candidate = evaluate_fixed_params(
            df,
            winner.params,
            symbol=symbol,
            costs=costs,
            n_folds=n_folds,
            train_frac=train_frac,
            feature_shift=NO_SHIFT,
        )
        if candidate is None:
            rows.append(
                {
                    "slippage_multiplier": multiplier,
                    "n_oos_trades": 0,
                    "expectancy_r": None,
                    "profit_factor": None,
                    "max_drawdown_pct": None,
                    "gate_pass": "FAIL",
                    "gate_reasons": ["no result at this cost level"],
                }
            )
            continue
        oos = candidate.test
        rows.append(
            {
                "slippage_multiplier": multiplier,
                "round_trip_cost_bps_at_1pct_atr": round(
                    costs.round_trip_cost_frac(0.01) * 10_000, 3
                ),
                "n_oos_trades": oos.n_trades,
                "expectancy_r": float(oos.expectancy_r),
                "profit_factor": (
                    float(oos.profit_factor) if math.isfinite(oos.profit_factor) else None
                ),
                "max_drawdown_pct": float(oos.max_drawdown_pct),
                "trades_per_day": float(oos.trades_per_day),
                "gate_pass": "PASS" if candidate.gate_pass else "FAIL",
                "gate_reasons": list(candidate.gate_reasons),
            }
        )
        log(
            f"    slippage x{multiplier:.1f}: expectancy {oos.expectancy_r:+.4f}R, "
            f"PF {oos.profit_factor:.3f}, n={oos.n_trades}, "
            f"gate {'PASS' if candidate.gate_pass else 'FAIL'}"
        )
    return rows


def _save_run(run: WfoRun15m, symbol: str, exit_mode: str, log: Any) -> None:
    stem = f"wfo_{symbol.replace('/', '_')}_{TIMEFRAME}_{exit_mode}"
    path = WFO_REPORT_DIR / f"{stem}.json"
    path.write_text(json.dumps(run.as_dict(top=5), indent=2, default=str) + "\n")
    log(f"    saved {path.relative_to(ROOT)}")


def process_symbol(
    symbol: str,
    *,
    days: int,
    n_folds: int,
    train_frac: float,
    stage_top: int,
    force_refresh: bool,
    skip_reoptimized_probe: bool,
    log_path: Path,
) -> list[SymbolResult15m] | None:
    """End-to-end for one symbol. ``None`` means the data could not be assembled."""
    log = lambda message: _log(log_path, message)  # noqa: E731

    log("\n" + "=" * 68)
    log(f"PROCESSING {symbol} ({TIMEFRAME})")
    log("=" * 68)

    try:
        df = load_15m(
            symbol,
            days=days,
            min_bars=MIN_BARS,
            force_refresh=force_refresh,
            progress=lambda message: log(f"  [data] {message}"),
        )
    except DataUnavailableError as exc:
        log(f"{symbol}: SKIPPED — {exc}")
        return None

    report: QualityReport15m = run_all_checks_15m(df)
    log(f"  {symbol}: {describe_span(report)}")
    log(f"  {symbol}: quality {'OK' if report.passed else 'FAIL'} — {report.details()}")

    quality_path = REPORT_DIR / f"quality_{symbol.replace('/', '_')}_{TIMEFRAME}.json"
    quality_path.write_text(json.dumps(report.as_dict(), indent=2, default=str) + "\n")
    log(f"  saved {quality_path.relative_to(ROOT)}")

    if not report.passed:
        log(f"{symbol}: REJECTED on data quality — {'; '.join(report.hard_fail_reasons)}")
        return [
            SymbolResult15m(
                symbol=symbol,
                architecture="",
                arm="",
                gate_pass="FAIL",
                n_oos_trades=0,
                win_rate=0.0,
                expectancy_r=0.0,
                max_drawdown_pct=0.0,
                profit_factor=0.0,
                wfo_efficiency=0.0,
                stability_frac=0.0,
                trades_per_day=0.0,
                avg_bars_held=0.0,
                partial_fill_rate=0.0,
                leakage_flag=None,
                gate_failure_reasons=["DATA_QUALITY_FAIL"],
                data_quality="FAIL",
                data_quality_details=report.details(),
                status=STATUS_REJECTED,
                status_reasons=[
                    f"data quality failed: {'; '.join(report.hard_fail_reasons)}"
                ],
            )
        ]

    results: list[SymbolResult15m] = []
    for exit_mode in TARGET_ARCHITECTURES:
        arm = ARCHITECTURE_ARM[exit_mode]
        label = ARCHITECTURES[exit_mode]
        log(f"\n  --- {symbol} / {arm} ({label}) ---")
        log(f"    grid: {grid_size(exit_mode)} parameter sets, stage_top={stage_top}")

        started = time.perf_counter()
        run = walk_forward_optimize_15m(
            df,
            exit_mode,
            symbol=symbol,
            costs=DEFAULT_COSTS,
            gate=GATE,
            n_folds=n_folds,
            train_frac=train_frac,
            stage_top=stage_top,
            feature_shift=NO_SHIFT,
            top=25,
            progress=lambda message: log(f"    [wfo] {message}"),
        )
        log(f"    WFO finished in {time.perf_counter() - started:.1f}s")
        _save_run(run, symbol, exit_mode, log)
        for note in run.notes:
            log(f"    note: {note}")

        winner = run.best
        if winner is None:
            results.append(
                SymbolResult15m(
                    symbol=symbol,
                    architecture=label,
                    arm=arm,
                    gate_pass="FAIL",
                    n_oos_trades=0,
                    win_rate=0.0,
                    expectancy_r=0.0,
                    max_drawdown_pct=0.0,
                    profit_factor=0.0,
                    wfo_efficiency=0.0,
                    stability_frac=0.0,
                    trades_per_day=0.0,
                    avg_bars_held=0.0,
                    partial_fill_rate=0.0,
                    leakage_flag=None,
                    gate_failure_reasons=["NO_CANDIDATES"],
                    data_quality="OK",
                    data_quality_details=report.details(),
                    status=STATUS_REJECTED,
                    status_reasons=["WFO produced no surviving candidates"],
                )
            )
            log("    no candidate survived stage 1 — REJECTED")
            continue

        oos = winner.test
        log(
            f"    winner: n={oos.n_trades} ({oos.trades_per_day:.2f}/day) "
            f"expectancy {oos.expectancy_r:+.4f}R PF {oos.profit_factor:.3f} "
            f"maxDD {oos.max_drawdown_pct:.2f}% stability {winner.stability_frac:.2f} "
            f"eff {winner.wfo_efficiency:.4f}"
        )
        log(f"    params: {winner.params.fingerprint()}")
        if not winner.gate_pass:
            log(f"    gate FAIL — {'; '.join(winner.gate_reasons)}")

        # Shift probe. On failure the evidence is absent, never assumed clean:
        # classify_status_15m treats a missing verdict as NEEDS_REVIEW.
        shift_payload: dict[str, Any] = {}
        try:
            validation = run_shift_validation_15m(
                df,
                run,
                symbol=symbol,
                costs=DEFAULT_COSTS,
                gate=GATE,
                thresholds=LEAKAGE,
                n_folds=n_folds,
                train_frac=train_frac,
                stage_top=stage_top,
                run_reoptimized=not skip_reoptimized_probe,
            )
            shift_payload = validation.as_dict()
            shift_path = (
                SHIFT_REPORT_DIR
                / f"shift_{symbol.replace('/', '_')}_{TIMEFRAME}_{exit_mode}.json"
            )
            shift_path.write_text(json.dumps(shift_payload, indent=2, default=str) + "\n")
            log(f"    shift verdict: {validation.verdict} — {validation.rationale}")
            log(f"    saved {shift_path.relative_to(ROOT)}")
        except Exception as exc:  # noqa: BLE001 — degrade to unproven, never to clean
            log(
                f"    shift validation FAILED ({type(exc).__name__}: {exc}); "
                f"reporting without shift evidence"
            )

        fixed_probe = shift_payload.get("fixed_probe") or {}
        reopt_probe = shift_payload.get("reoptimized_probe") or {}

        sensitivity = run_cost_sensitivity(
            df,
            winner,
            symbol=symbol,
            n_folds=n_folds,
            train_frac=train_frac,
            log=log,
        )

        gate_pass = "PASS" if winner.gate_pass else "FAIL"
        flag = _leakage_flag(winner.wfo_efficiency)
        status, status_reasons = classify_status_15m(
            gate_pass=gate_pass,
            leakage_flag=flag,
            fixed_probe_verdict=fixed_probe.get("verdict"),
            shift_verdict=shift_payload.get("verdict"),
        )
        log(f"    status: {status}" + (f" — {'; '.join(status_reasons)}" if status_reasons else ""))

        results.append(
            SymbolResult15m(
                symbol=symbol,
                architecture=label,
                arm=arm,
                gate_pass=gate_pass,
                n_oos_trades=oos.n_trades,
                win_rate=float(oos.win_rate),
                expectancy_r=float(oos.expectancy_r),
                max_drawdown_pct=float(oos.max_drawdown_pct),
                profit_factor=(
                    float(oos.profit_factor) if math.isfinite(oos.profit_factor) else 0.0
                ),
                wfo_efficiency=(
                    float(winner.wfo_efficiency)
                    if math.isfinite(winner.wfo_efficiency)
                    else 0.0
                ),
                stability_frac=float(winner.stability_frac),
                trades_per_day=float(oos.trades_per_day),
                avg_bars_held=float(oos.avg_bars_held),
                partial_fill_rate=float(oos.partial_fill_rate),
                leakage_flag=flag,
                gate_failure_reasons=list(winner.gate_reasons),
                shift_verdict=shift_payload.get("verdict"),
                shift_rationale=shift_payload.get("rationale"),
                fixed_probe_verdict=fixed_probe.get("verdict"),
                fixed_probe_rationale=fixed_probe.get("rationale"),
                reopt_verdict=reopt_probe.get("verdict"),
                reopt_rationale=reopt_probe.get("rationale"),
                cost_sensitivity=sensitivity,
                selection_spread=(
                    run.selection_spread.as_dict() if run.selection_spread else None
                ),
                data_quality="OK",
                data_quality_details=report.details(),
                params=winner.params.to_dict(),
                status=status,
                status_reasons=status_reasons,
            )
        )

    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline WFO validation for the independent 15m architecture"
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=sorted(SYMBOLS_15M),
        help=f"Symbols to process (registered: {sorted(SYMBOLS_15M)})",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_DAYS,
        help=f"Days of 15m history (default: {DEFAULT_DAYS})",
    )
    parser.add_argument(
        "--stage-top",
        type=int,
        default=DEFAULT_STAGE_TOP,
        help=(
            f"Stage-1 shortlist size (default: {DEFAULT_STAGE_TOP}). Search breadth "
            f"only — not an acceptance criterion."
        ),
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-download data even when a deep enough parquet cache exists",
    )
    parser.add_argument(
        "--skip-reoptimized-probe",
        action="store_true",
        help=(
            "Run only the decisive fixed-parameter shift probe. Halves runtime and "
            "cannot soften a verdict — the re-optimized arm only ever escalates."
        ),
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Log path (default: reports/15m/wfo_batch_15m_<timestamp>.log)",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    unknown = [symbol for symbol in args.symbols if symbol not in SYMBOLS_15M]
    if unknown:
        parser.error(
            f"unregistered symbol(s) {unknown}. The 15m pilot is scoped to "
            f"{sorted(SYMBOLS_15M)}; widening it is a deliberate code change, not "
            f"a command-line flag."
        )

    ensure_dirs()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = (
        Path(args.log_file)
        if args.log_file
        else REPORT_DIR / f"wfo_batch_15m_{timestamp}.log"
    )
    log_path.write_text(f"# 15m WFO validation run {timestamp}\n", encoding="utf-8")

    _log(log_path, f"Track: independent {TIMEFRAME} architecture (offline validation only)")
    _log(log_path, f"Symbols: {args.symbols}")
    _log(log_path, f"Architectures: {[ARCHITECTURE_ARM[m] for m in TARGET_ARCHITECTURES]}")
    _log(
        log_path,
        f"Folds: {DEFAULT_N_FOLDS} anchored, train_frac={DEFAULT_WF_SPLIT}, "
        f"stage_top={args.stage_top}",
    )
    _log(log_path, f"Gate: {asdict(GATE)}")
    _log(log_path, f"Leakage thresholds: {asdict(LEAKAGE)}")
    _log(log_path, f"Costs: {DEFAULT_COSTS.as_dict()}")
    _log(log_path, f"Reports: {REPORT_DIR.relative_to(ROOT)}")

    _log(log_path, "Warming Numba kernels...")
    warmup_numba_15m()
    _log(log_path, "Numba warmup complete")

    all_results: list[SymbolResult15m] = []
    skipped: list[tuple[str, str]] = []

    for symbol in args.symbols:
        try:
            results = process_symbol(
                symbol,
                days=args.days,
                n_folds=DEFAULT_N_FOLDS,
                train_frac=DEFAULT_WF_SPLIT,
                stage_top=args.stage_top,
                force_refresh=args.force_refresh,
                skip_reoptimized_probe=args.skip_reoptimized_probe,
                log_path=log_path,
            )
        except Exception as exc:  # noqa: BLE001 — one symbol must not lose the batch
            _log(log_path, f"ERROR processing {symbol}: {type(exc).__name__}: {exc}")
            import traceback

            traceback.print_exc(file=sys.stderr)
            skipped.append((symbol, f"error: {type(exc).__name__}: {exc}"))
            continue

        if results is None:
            skipped.append((symbol, "data_unavailable"))
            continue
        all_results.extend(results)

    summary = BatchSummary15m(
        timestamp=timestamp,
        symbols=list(args.symbols),
        results=all_results,
        skipped=skipped,
    )

    csv_path = REPORT_DIR / f"wfo_batch_15m_summary_{timestamp}.csv"
    summary.to_dataframe().to_csv(csv_path, index=False)
    _log(log_path, f"\nSaved CSV: {csv_path.relative_to(ROOT)}")

    json_path = REPORT_DIR / f"wfo_batch_15m_summary_{timestamp}.json"
    json_path.write_text(
        json.dumps(
            {
                "timestamp": timestamp,
                "track": f"independent {TIMEFRAME} architecture",
                "timeframe": TIMEFRAME,
                "symbols": list(args.symbols),
                "architectures": {
                    ARCHITECTURE_ARM[mode]: ARCHITECTURES[mode]
                    for mode in TARGET_ARCHITECTURES
                },
                "grid_sizes": {
                    ARCHITECTURE_ARM[mode]: grid_size(mode)
                    for mode in TARGET_ARCHITECTURES
                },
                "wfo_config": {
                    "n_folds": DEFAULT_N_FOLDS,
                    "train_frac": DEFAULT_WF_SPLIT,
                    "stage_top": args.stage_top,
                    "days_requested": args.days,
                    "min_bars": MIN_BARS,
                    "probe_shift": LEAKAGE_PROBE_SHIFT,
                    "reoptimized_probe_run": not args.skip_reoptimized_probe,
                },
                "gate_thresholds": asdict(GATE),
                "effective_min_oos_trades": GATE.effective_min_oos_trades,
                "leakage_thresholds": asdict(LEAKAGE),
                "costs": DEFAULT_COSTS.as_dict(),
                "sensitivity_multipliers": list(SENSITIVITY_MULTIPLIERS),
                "status_counts": summary.status_counts(),
                "results": [result.to_dict() for result in all_results],
                "skipped": [
                    {"symbol": symbol, "reason": reason} for symbol, reason in skipped
                ],
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    _log(log_path, f"Saved JSON: {json_path.relative_to(ROOT)}")

    md_path = REPORT_DIR / f"wfo_batch_15m_summary_{timestamp}.md"
    counts = summary.status_counts()
    md_path.write_text(
        f"# 15m WFO Validation Summary ({timestamp})\n\n"
        f"Independent {TIMEFRAME} architecture — offline validation only, not "
        f"connected to any live or paper engine.\n\n"
        f"Status counts (categories are disjoint and never summed together): "
        f"{counts}\n\n" + summary.to_markdown() + "\n"
    )
    _log(log_path, f"Saved Markdown: {md_path.relative_to(ROOT)}")

    print("\n" + "=" * 78)
    print(f"15m WFO VALIDATION SUMMARY — {counts}")
    print("=" * 78)
    print(summary.to_markdown())
    if skipped:
        print(f"\nSkipped: {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
