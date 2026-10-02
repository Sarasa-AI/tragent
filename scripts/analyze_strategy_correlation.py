#!/usr/bin/env python3
"""Portfolio correlation report for WFO-validated strategy returns.

Correlation is computed from strategy equity-curve returns over identical OOS
fold timestamps, never from raw price returns. Only ordinary-gate PASS plus a
clean fixed shift probe is eligible; quarantined or ambiguous cells are
excluded before any backtest is run.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.backtest.metrics import (  # noqa: E402
    annualized_sharpe_ratio,
    max_drawdown_pct,
    profit_factor_from_pnls,
)
from data.storage.parquet_store import ParquetStore  # noqa: E402
from engine.optimize import (  # noqa: E402
    DEFAULT_N_FOLDS,
    DEFAULT_WF_SPLIT,
    MAX_OOS_DRAWDOWN_PCT,
    MIN_OOS_TRADES,
    MIN_STABILITY_FRAC,
    DonchianAtrParamSet,
    iter_anchored_windows,
    run_atr_backtest,
)

NO_CLEAR_LEAKAGE = "NO_CLEAR_LEAKAGE"
RISK_PER_TRADE_PCT = 1.0

ARCH_USE_REGIME = {
    "baseline_no_regime_fixed_rr": False,
    "regime_fixed_rr": True,
    "regime_chandelier": True,
    "regime_partial_tp": True,
}
ARM_TO_ARCH = {
    "a": "baseline_no_regime_fixed_rr",
    "b": "regime_fixed_rr",
    "c": "regime_chandelier",
    "d": "regime_partial_tp",
}
ARCH_TO_ARM = {arch: arm for arm, arch in ARM_TO_ARCH.items()}


def markdown_matrix(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = ["| strategy | " + " | ".join(columns) + " |"]
    lines.append("|---|" + "---:|" * len(columns))
    for index, row in frame.iterrows():
        values = [f"{float(row[column]):.3f}" for column in frame.columns]
        lines.append(f"| {index} | " + " | ".join(values) + " |")
    return "\n".join(lines)


@dataclass(frozen=True)
class Candidate:
    symbol: str
    architecture: str
    arm: str
    params: DonchianAtrParamSet
    metrics: dict[str, Any]
    source: str

    @property
    def key(self) -> str:
        return f"{self.symbol}::{self.architecture}"


@dataclass(frozen=True)
class StrategySeries:
    pnl_returns: pd.Series
    trade_returns: pd.Series
    trade_count: int


def _param_set(row: dict[str, Any]) -> DonchianAtrParamSet:
    return DonchianAtrParamSet(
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


def _as_float(value: Any, default: float = float("nan")) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _artifact_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    metrics = dict(payload.get("oos_metrics", {}) or {})
    return {
        "n_oos_trades": _as_int(
            metrics.get("n_oos_trades", metrics.get("total_trades"))
        ),
        "win_rate": _as_float(metrics.get("win_rate")),
        "expectancy_r": _as_float(metrics.get("expectancy_r")),
        "max_drawdown_pct": _as_float(metrics.get("max_drawdown_pct")),
        "profit_factor": _as_float(metrics.get("profit_factor")),
        "wfo_efficiency": _as_float(metrics.get("wfo_efficiency")),
        "stability_frac": _as_float(metrics.get("stability_frac")),
        "leakage_flag": payload.get("leakage_flag"),
    }


def _ordinary_gate_failures(metrics: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    n_trades = _as_int(metrics.get("n_oos_trades"))
    expectancy = _as_float(metrics.get("expectancy_r"))
    drawdown = _as_float(metrics.get("max_drawdown_pct"))
    stability = _as_float(metrics.get("stability_frac"))

    if n_trades < MIN_OOS_TRADES:
        reasons.append(f"n_trades={n_trades} < {MIN_OOS_TRADES}")
    if not (expectancy > 0.0):
        reasons.append(f"expectancy_r={expectancy:.4f} <= 0")
    if math.isfinite(drawdown) and drawdown > MAX_OOS_DRAWDOWN_PCT:
        reasons.append(f"max_dd={drawdown:.2f}% > {MAX_OOS_DRAWDOWN_PCT}%")
    if math.isfinite(stability) and stability < MIN_STABILITY_FRAC:
        reasons.append(f"stability_frac={stability:.2f} < {MIN_STABILITY_FRAC}")
    return reasons


def _best_params(
    report_dir: Path,
    symbol: str,
    architecture: str,
    row_params: dict[str, Any] | None = None,
) -> tuple[DonchianAtrParamSet | None, str]:
    """Resolve the winning parameter set, returning ``(params, provenance)``.

    Preference order, strongest evidence first:

    1. ``row_params`` — the parameter set the batch run itself selected for this
       symbol/architecture. This is the only source that is guaranteed to match
       the metrics reported alongside it, so it wins whenever present.
    2. The per-symbol ``wfo_arch_compare_*.json`` top export, when one exists.
    3. A ``VALIDATED`` WFO artifact for the same symbol/architecture.
    """
    if row_params:
        return _param_set(dict(row_params)), "batch_summary_row"

    path = report_dir / f"wfo_arch_compare_{symbol.replace('/', '_')}_4h.json"
    matches: list[dict[str, Any]] = []
    if path.exists():
        rows = json.loads(path.read_text(encoding="utf-8"))
        matches = [row for row in rows if row.get("architecture") == architecture]
    if not matches:
        for artifact_path in sorted((ROOT / "artifacts" / "wfo").glob("*.json")):
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            if (
                artifact.get("symbol") == symbol
                and artifact.get("architecture") == architecture
                and artifact.get("deployment_status", "VALIDATED").upper()
                == "VALIDATED"
            ):
                return _param_set(dict(artifact["params"])), f"artifact:{artifact_path.name}"
        return None, "unresolved"
    matches.sort(key=lambda row: int(row.get("rank", 10**9)))
    return _param_set(matches[0]), f"arch_compare:{path.name}"


def load_candidates(
    batch_json: Path,
    report_dir: Path,
    *,
    efficiency_flag_policy: str = "arm_c_only",
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    """Select correlation-eligible combinations, and record every exclusion.

    Eligibility always requires an ordinary gate ``PASS`` and a clean
    fixed-parameter shift probe. ``efficiency_flag_policy`` controls how the
    *independent* WFO-efficiency heuristic is treated:

    ``arm_c_only``
        Historical project behaviour: the efficiency flag excludes Architecture
        C only. Reproduces the previously published portfolio.
    ``strict``
        The efficiency flag excludes any architecture. This is the rule the
        portfolio-expansion task specifies for newly screened symbols.

    Neither setting can admit a combination the gate or the shift probe
    rejected — the policy only ever removes candidates.
    """
    if efficiency_flag_policy not in {"arm_c_only", "strict"}:
        raise ValueError(f"unknown efficiency_flag_policy: {efficiency_flag_policy!r}")

    payload = json.loads(batch_json.read_text(encoding="utf-8"))
    candidates: list[Candidate] = []
    excluded: list[dict[str, Any]] = []

    for row in payload.get("results", []):
        arch = ARM_TO_ARCH.get(str(row.get("arm", "")).lower())
        symbol = str(row.get("symbol"))
        if arch not in ARCH_USE_REGIME:
            continue

        def drop(reason: str) -> None:
            excluded.append(
                {
                    "symbol": symbol,
                    "architecture": arch,
                    "arm": row.get("arm"),
                    "reason": reason,
                    "gate_pass": row.get("gate_pass"),
                    "leakage_flag": row.get("leakage_flag"),
                    "fixed_probe_verdict": row.get("fixed_probe_verdict"),
                    "batch_status": row.get("status"),
                }
            )

        if row.get("gate_pass") != "PASS":
            drop("ordinary WFO gate did not pass")
            continue
        if row.get("fixed_probe_verdict") != "NO_CLEAR_LEAKAGE":
            drop(
                "fixed-parameter shift probe not clean: "
                f"{row.get('fixed_probe_verdict')}"
            )
            continue
        # The WFO-efficiency heuristic is independent of the shift probe. A
        # combination it flags is provisional, never validated.
        if row.get("leakage_flag") and (
            efficiency_flag_policy == "strict" or arch == "regime_chandelier"
        ):
            drop(
                "WFO-efficiency heuristic flagged "
                f"{row.get('leakage_flag')} (policy={efficiency_flag_policy})"
            )
            continue

        params, provenance = _best_params(
            report_dir, symbol, arch, row.get("params")
        )
        if params is None:
            drop("winning parameter set could not be resolved")
            continue
        candidates.append(
            Candidate(
                symbol=symbol,
                architecture=arch,
                arm=str(row["arm"]),
                params=params,
                metrics={
                    key: row.get(key)
                    for key in (
                        "n_oos_trades",
                        "win_rate",
                        "expectancy_r",
                        "max_drawdown_pct",
                        "profit_factor",
                        "wfo_efficiency",
                        "stability_frac",
                        "leakage_flag",
                    )
                },
                source=f"{batch_json} ({provenance})",
            )
        )
    return candidates, excluded


def load_artifact_candidates(
    artifact_paths: list[Path],
    *,
    efficiency_flag_policy: str = "arm_c_only",
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    """Load supplemental VALIDATED candidates from WFO metadata artifacts."""
    if efficiency_flag_policy not in {"arm_c_only", "strict"}:
        raise ValueError(f"unknown efficiency_flag_policy: {efficiency_flag_policy!r}")

    candidates: list[Candidate] = []
    excluded: list[dict[str, Any]] = []
    for path in artifact_paths:
        if not path.exists():
            excluded.append(
                {
                    "symbol": "",
                    "architecture": "",
                    "arm": "",
                    "reason": f"artifact not found: {path}",
                    "gate_pass": None,
                    "leakage_flag": None,
                    "fixed_probe_verdict": None,
                    "batch_status": None,
                }
            )
            continue

        payload = json.loads(path.read_text(encoding="utf-8"))
        symbol = str(payload.get("symbol", ""))
        arch = str(payload.get("architecture", ""))
        arm = str(payload.get("arm") or ARCH_TO_ARM.get(arch, ""))

        def drop(reason: str) -> None:
            excluded.append(
                {
                    "symbol": symbol,
                    "architecture": arch,
                    "arm": arm,
                    "reason": reason,
                    "gate_pass": payload.get("oos_metrics", {}).get("gate_pass"),
                    "leakage_flag": payload.get("leakage_flag"),
                    "fixed_probe_verdict": (
                        payload.get("shift_validation", {}) or {}
                    ).get("verdict"),
                    "batch_status": payload.get("deployment_status"),
                    "source": str(path),
                }
            )

        if arch not in ARCH_USE_REGIME:
            drop(f"unsupported architecture: {arch}")
            continue
        if str(payload.get("deployment_status", "VALIDATED")).upper() != "VALIDATED":
            drop(f"artifact status is {payload.get('deployment_status')}")
            continue
        params = payload.get("params")
        if not isinstance(params, dict):
            drop("winning parameter set could not be resolved")
            continue
        metrics = _artifact_metrics(payload)
        failures = _ordinary_gate_failures(metrics)
        if failures:
            drop("ordinary WFO gate did not pass: " + "; ".join(failures))
            continue
        shift_verdict = (payload.get("shift_validation", {}) or {}).get("verdict")
        if shift_verdict != NO_CLEAR_LEAKAGE:
            drop(f"fixed-parameter shift probe not clean: {shift_verdict}")
            continue
        leakage_flag = payload.get("leakage_flag")
        if leakage_flag and (
            efficiency_flag_policy == "strict" or arch == "regime_chandelier"
        ):
            drop(
                "WFO-efficiency heuristic flagged "
                f"{leakage_flag} (policy={efficiency_flag_policy})"
            )
            continue

        candidates.append(
            Candidate(
                symbol=symbol,
                architecture=arch,
                arm=arm,
                params=_param_set(params),
                metrics=metrics,
                source=f"artifact:{path}",
            )
        )
    return candidates, excluded


def oos_series(candidate: Candidate, parquet_dir: Path) -> StrategySeries:
    df = ParquetStore(parquet_dir).load(candidate.symbol, "4h")
    if df.empty:
        raise ValueError(f"missing cached 4h data for {candidate.symbol}")
    pnl_returns: list[pd.Series] = []
    trade_returns: list[pd.Series] = []
    trade_count = 0
    for window in iter_anchored_windows(
        len(df), n_folds=DEFAULT_N_FOLDS, train_frac=DEFAULT_WF_SPLIT
    ):
        fold = df.iloc[window.test_start : window.test_end].reset_index(drop=True)
        result = run_atr_backtest(
            fold,
            candidate.params,
            strategy="donchian_atr",
            use_regime_filter=ARCH_USE_REGIME[candidate.architecture],
        )
        # Binance sources use both exact-hour and ``...:59.999`` close stamps;
        # normalize to the common 4h bar bucket before aligning symbols.
        timestamps = pd.to_datetime(fold["timestamp"], utc=True).dt.floor("4h")
        equity = pd.Series(result.equity_curve, index=timestamps, dtype=float)
        pnl_returns.append((equity.diff().fillna(0.0) / 10_000.0))

        trade_rows: dict[pd.Timestamp, float] = {}
        for trade in result.trade_records:
            trade_count += 1
            ts = pd.Timestamp(trade.exit_time).tz_convert("UTC").floor("4h")
            trade_rows[ts] = trade_rows.get(ts, 0.0) + (
                float(trade.r_multiple) * RISK_PER_TRADE_PCT / 100.0
            )
        if trade_rows:
            trade_returns.append(pd.Series(trade_rows, dtype=float))

    pnl = pd.concat(pnl_returns).sort_index()
    pnl = pnl[~pnl.index.duplicated(keep="last")].rename(candidate.key)
    if trade_returns:
        trades = pd.concat(trade_returns).groupby(level=0).sum().sort_index()
    else:
        trades = pd.Series(dtype=float)
    trades = trades.rename(candidate.key)
    return StrategySeries(
        pnl_returns=pnl,
        trade_returns=trades,
        trade_count=trade_count,
    )


def oos_returns(candidate: Candidate, parquet_dir: Path) -> pd.Series:
    """Backward-compatible helper: bar-level OOS PnL returns."""
    return oos_series(candidate, parquet_dir).pnl_returns


def _correlation_flags(correlation: pd.DataFrame) -> list[dict[str, Any]]:
    redundant: list[dict[str, Any]] = []
    for i, left in enumerate(correlation.columns):
        for right in correlation.columns[i + 1 :]:
            value = float(correlation.loc[left, right])
            if math.isfinite(value) and value > 0.7:
                redundant.append({"left": left, "right": right, "correlation": value})
    return redundant


def _portfolio_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    portfolio_returns = frame.sum(axis=1)
    equity = (1.0 + portfolio_returns).cumprod() * 10_000.0
    total_return_pct = (
        (float(equity.iloc[-1]) / 10_000.0 - 1.0) * 100.0
        if not equity.empty
        else 0.0
    )
    return {
        "strategies": len(frame.columns),
        "bars": len(frame),
        "total_return_pct": total_return_pct,
        "max_drawdown_pct": max_drawdown_pct(equity.tolist()),
        "annualized_sharpe": annualized_sharpe_ratio(portfolio_returns, frame.index),
        "profit_factor": profit_factor_from_pnls(portfolio_returns.tolist()),
        "mean_bar_return": float(portfolio_returns.mean()) if len(portfolio_returns) else 0.0,
        "return_source": (
            "sum of strategy OOS bar PnL returns with 1.0% risk per trade "
            "for every strategy"
        ),
    }


def _matrix_subset(
    correlation: pd.DataFrame,
    *,
    focus: str,
    references: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if focus not in correlation.columns:
        return rows
    for key in sorted(references):
        if key in correlation.columns:
            rows.append(
                {
                    "left": focus,
                    "right": key,
                    "correlation": float(correlation.loc[focus, key]),
                    "flag_gt_0_7": bool(float(correlation.loc[focus, key]) > 0.7),
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-json",
        default="reports/wfo_batch_summary_20260822_161902.json",
        help="batch summary containing the validated 4h C/D set",
    )
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--parquet-dir", default="data/parquet")
    parser.add_argument("--out-dir", default="reports")
    parser.add_argument(
        "--efficiency-flag-policy",
        choices=("arm_c_only", "strict"),
        default="arm_c_only",
        help=(
            "how the independent WFO-efficiency heuristic gates eligibility: "
            "arm_c_only reproduces historical project behaviour; strict excludes "
            "any flagged architecture. Never admits extra candidates."
        ),
    )
    parser.add_argument(
        "--label",
        default=None,
        help="optional suffix for the output filenames (keeps runs side by side)",
    )
    parser.add_argument(
        "--extra-artifact",
        action="append",
        default=["artifacts/wfo/eth_arch_b.json"],
        help=(
            "supplemental validated WFO artifact to include in the portfolio "
            "matrix; repeatable"
        ),
    )
    args = parser.parse_args()

    batch_json = Path(args.batch_json)
    candidates, excluded = load_candidates(
        batch_json,
        Path(args.report_dir),
        efficiency_flag_policy=args.efficiency_flag_policy,
    )
    artifact_paths = [
        Path(item) if Path(item).is_absolute() else ROOT / item
        for item in (args.extra_artifact or [])
    ]
    extra_candidates, artifact_excluded = load_artifact_candidates(
        artifact_paths,
        efficiency_flag_policy=args.efficiency_flag_policy,
    )
    seen = {candidate.key for candidate in candidates}
    for candidate in extra_candidates:
        if candidate.key not in seen:
            candidates.append(candidate)
            seen.add(candidate.key)
    excluded.extend(artifact_excluded)
    if not candidates:
        raise SystemExit("no gate-passing, shift-clean 4h candidates found")

    series_by_key = {
        candidate.key: oos_series(candidate, Path(args.parquet_dir))
        for candidate in candidates
    }
    pnl_frame = pd.concat(
        [series_by_key[candidate.key].pnl_returns for candidate in candidates],
        axis=1,
        join="inner",
    ).dropna(how="any")
    if pnl_frame.empty:
        raise SystemExit("validated strategies have no overlapping OOS timestamps")
    trade_frame = pd.concat(
        [series_by_key[candidate.key].trade_returns for candidate in candidates],
        axis=1,
        sort=False,
    ).reindex(pnl_frame.index, fill_value=0.0)
    pnl_correlation = pnl_frame.corr()
    trade_correlation = trade_frame.corr()

    pnl_redundant = _correlation_flags(pnl_correlation)
    trade_redundant = _correlation_flags(trade_correlation)
    baseline_keys = {
        "BTC/USDT::regime_partial_tp",
        "ETH/USDT::regime_partial_tp",
    }
    eth_b_key = "ETH/USDT::regime_fixed_rr"
    portfolio_metrics = {
        "all_candidates": _portfolio_metrics(pnl_frame),
    }
    present_baseline = [key for key in sorted(baseline_keys) if key in pnl_frame.columns]
    if present_baseline:
        portfolio_metrics["btc_d_eth_d"] = _portfolio_metrics(
            pnl_frame[present_baseline]
        )
    if eth_b_key in pnl_frame.columns and present_baseline:
        portfolio_metrics["btc_d_eth_b_eth_d"] = _portfolio_metrics(
            pnl_frame[present_baseline + [eth_b_key]]
        )
    eth_b_comparisons = {
        "pnl_series": _matrix_subset(
            pnl_correlation,
            focus=eth_b_key,
            references=baseline_keys,
        ),
        "trade_level_returns": _matrix_subset(
            trade_correlation,
            focus=eth_b_key,
            references=baseline_keys,
        ),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{args.label}" if args.label else ""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"portfolio_validation_summary_{timestamp}{suffix}.json"
    md_path = out_dir / f"portfolio_validation_summary_{timestamp}{suffix}.md"
    json_path.write_text(
        json.dumps(
            {
                "timeframe": "4h",
                "return_source": (
                    "WFO OOS strategy returns under the repository's equal "
                    "1.0% risk-per-trade convention"
                ),
                "batch_json": str(batch_json),
                "extra_artifacts": [str(path) for path in artifact_paths],
                "efficiency_flag_policy": args.efficiency_flag_policy,
                "overlap_bars": len(pnl_frame),
                "overlap_start": str(pnl_frame.index.min()),
                "overlap_end": str(pnl_frame.index.max()),
                "candidates": [
                    {
                        **asdict(candidate),
                        "params": asdict(candidate.params),
                        "trade_count_recomputed": series_by_key[
                            candidate.key
                        ].trade_count,
                    }
                    for candidate in candidates
                ],
                "excluded": excluded,
                "correlations": pnl_correlation.to_dict(),
                "pnl_series_correlations": pnl_correlation.to_dict(),
                "trade_level_return_correlations": trade_correlation.to_dict(),
                "eth_b_comparisons": eth_b_comparisons,
                "portfolio_metrics": portfolio_metrics,
                "redundant_pairs_gt_0_7": pnl_redundant,
                "pnl_series_pairs_gt_0_7": pnl_redundant,
                "trade_level_return_pairs_gt_0_7": trade_redundant,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Portfolio Validation Summary",
        "",
        "Timeframe: `4h` only. Correlations use overlapping WFO OOS strategy ",
        "returns, not raw price returns. PnL-series returns are per-bar OOS ",
        "PnL changes; trade-level returns are sparse exit-bar R multiples ",
        f"scaled by {RISK_PER_TRADE_PCT:.1f}% risk per trade.",
        "",
        f"Batch source: `{batch_json}`  ",
        "Extra artifacts: "
        + (
            ", ".join(f"`{path}`" for path in artifact_paths)
            if artifact_paths
            else "None"
        )
        + "  ",
        f"WFO-efficiency flag policy: `{args.efficiency_flag_policy}`  ",
        f"Overlapping OOS bars: {len(pnl_frame)}",
        "",
        "## Correlation-eligible combinations",
        "",
    ]
    for candidate in candidates:
        flag = candidate.metrics.get("leakage_flag")
        flag_note = f", wfo_eff_flag={flag}" if flag else ""
        lines.append(
            f"- `{candidate.key}`: PF={candidate.metrics['profit_factor']}, "
            f"E[R]={candidate.metrics['expectancy_r']}, "
            f"MDD={candidate.metrics['max_drawdown_pct']}%, "
                f"trades={candidate.metrics['n_oos_trades']}{flag_note}"
        )
    lines.extend(
        ["", "## PnL-Series Correlation", "", markdown_matrix(pnl_correlation), ""]
    )
    lines.extend(
        [
            "",
            "## Trade-Level Return Correlation",
            "",
            markdown_matrix(trade_correlation),
            "",
        ]
    )
    lines.extend(["## ETH-B vs D Arms", ""])
    if eth_b_comparisons["pnl_series"] or eth_b_comparisons["trade_level_returns"]:
        for family, rows in eth_b_comparisons.items():
            label = family.replace("_", " ")
            lines.append(f"### {label}")
            lines.append("")
            for row in rows:
                flag = " > 0.7" if row["flag_gt_0_7"] else ""
                lines.append(
                    f"- `{row['left']}` vs `{row['right']}`: "
                    f"{row['correlation']:.3f}{flag}"
                )
            lines.append("")
    else:
        lines.append("ETH-B was not present in the eligible candidate set.")
        lines.append("")
    lines.append("## Portfolio Metrics")
    lines.append("")
    for label, metrics in portfolio_metrics.items():
        lines.append(
            f"- `{label}`: return={metrics['total_return_pct']:.2f}%, "
            f"MDD={metrics['max_drawdown_pct']:.2f}%, "
            f"Sharpe={metrics['annualized_sharpe']:.3f}, "
            f"PF={metrics['profit_factor']:.3f}, "
            f"strategies={metrics['strategies']}"
        )
    lines.append("")
    if pnl_redundant or trade_redundant:
        lines.append("## Redundant pairs (> 0.7)")
        lines.append("")
        for row in pnl_redundant:
            lines.append(
                f"- PnL-series `{row['left']}` vs `{row['right']}`: "
                f"{row['correlation']:.3f}"
            )
        for row in trade_redundant:
            lines.append(
                f"- Trade-level `{row['left']}` vs `{row['right']}`: "
                f"{row['correlation']:.3f}"
            )
    else:
        lines.extend(["## Redundant pairs (> 0.7)", "", "None."])
    lines.extend(["", "## Excluded from the correlation matrix", ""])
    if excluded:
        lines.append("| symbol | arm | reason |")
        lines.append("|---|---|---|")
        for row in excluded:
            lines.append(f"| {row['symbol']} | {row['arm']} | {row['reason']} |")
    else:
        lines.append("None.")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md_path)
    print(json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
