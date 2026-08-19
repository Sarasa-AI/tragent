#!/usr/bin/env python3
"""
Build per-strategy WFO metadata artifacts from the ORIGINAL production reports.

Why
---
The production WFO recorded its timeframe only in report *filenames*
(``wfo_comparative_summary_ETH_USDT_4h.csv``). A live engine cannot check its
configured timeframe against a filename, so this script distills the originals
into a typed, machine-checkable artifact per strategy:

    artifacts/wfo/eth_arch_c.json
    artifacts/wfo/eth_arch_d.json

``engine.strategy_config.load_validated_strategy`` reads these at startup and
refuses to run when the live timeframe or any WFO-critical parameter differs.

Guarantees
----------
* The original reports under ``reports/`` are opened **read-only** and never
  rewritten. Output goes to a separate ``artifacts/wfo/`` tree.
* Every field records where it came from (``provenance.sources`` with sha256),
  so an artifact can be re-derived and diffed at any time.
* Nothing is invented. Architecture D's parameter set was **not** retained by
  the original top-10 export (that pool held only arms b and c), so it is taken
  from the shift-validation baseline arm — a ``feature_shift=0`` re-run of the
  same optimization — and labelled ``params_source`` accordingly. If that run is
  absent the script fails rather than guessing.

Usage
-----
    python3 scripts/run_shift_validation.py          # produces the baseline arm
    python3 scripts/build_wfo_metadata.py            # then build artifacts
    python3 scripts/build_wfo_metadata.py --emit-config   # + starter YAML
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.optimize import ARCHITECTURE_ARM_LETTER  # noqa: E402
from engine.strategy_config import WFO_CRITICAL_PARAMS, sha256_of  # noqa: E402

SCHEMA_VERSION = 1

# Strategies to publish: (config stem, strategy_id, architecture key)
STRATEGIES: tuple[tuple[str, str, str], ...] = (
    ("eth_arch_c", "Architecture-C-ETH", "regime_chandelier"),
    ("eth_arch_d", "Architecture-D-ETH", "regime_partial_tp"),
)

# The production WFO configuration these artifacts were produced under.
# Mirrors scripts/run_wfo_arch_compare_multisymbol.py at the time of the run.
ORIGINAL_WFO_CONFIG: dict[str, Any] = {
    "wf_split": 0.6,
    "n_folds": 5,
    "stage_top": 200,
    "top": 10,
    "days": 3000,
    "strategy": "donchian_atr",
    "runner": "scripts/run_wfo_arch_compare_multisymbol.py",
}

# Default per-strategy portfolio allocation for the emitted starter configs.
DEFAULT_ALLOCATION: dict[str, float] = {
    "Architecture-D-ETH": 0.60,
    "Architecture-C-ETH": 0.40,
}


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None:
        return None
    if isinstance(value, (int, float, str, bool)):
        return value
    return str(value)


def _row_metrics(row: pd.Series) -> dict[str, Any]:
    return {
        "profit_factor": _clean(row.get("profit_factor")),
        "win_rate": _clean(row.get("win_rate")),
        "expectancy_r": _clean(row.get("expectancy_r")),
        "max_drawdown_pct": _clean(row.get("max_drawdown_pct")),
        "total_trades": _clean(row.get("total_trades")),
        "wfo_efficiency": _clean(row.get("wfo_efficiency")),
        "stability_frac": _clean(row.get("stability_frac")),
        "flag": _clean(row.get("flag")),
        "gate_pass": _clean(row.get("gate_pass")),
    }


def _normalize_params(raw: dict[str, Any]) -> dict[str, Any]:
    """Project an arbitrary candidate row onto the WFO-critical parameter set."""
    out: dict[str, Any] = {}
    for name in WFO_CRITICAL_PARAMS:
        if name not in raw:
            raise SystemExit(
                f"candidate row is missing WFO-critical parameter {name!r}; "
                f"available keys: {sorted(raw)}"
            )
        value = raw[name]
        if isinstance(value, str) and value.strip() == "":
            value = None
        out[name] = _clean(value)
    # fixed_rr does not use a trail; record None so comparison is unambiguous.
    if out.get("exit_mode") == "fixed_rr":
        out["atr_mult_trail"] = None
    return out


def load_arch_params_from_report(
    arch_json: Path, architecture: str
) -> dict[str, Any] | None:
    """Best-ranked candidate parameters for ``architecture`` from the top-N export."""
    if not arch_json.exists():
        return None
    payload = json.loads(arch_json.read_text(encoding="utf-8"))
    rows = [r for r in payload if str(r.get("architecture")) == architecture]
    if not rows:
        return None
    rows.sort(key=lambda r: int(r.get("rank", 10**6)))
    return _normalize_params(rows[0])


def load_arch_params_from_shift_baseline(
    shift_json: Path, architecture: str
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Baseline (``feature_shift=0``) params + shift verdict for ``architecture``."""
    if not shift_json.exists():
        return None
    payload = json.loads(shift_json.read_text(encoding="utf-8"))
    for res in payload.get("results", []):
        if str(res.get("architecture")) != architecture:
            continue
        baseline = res.get("baseline") or {}
        params = baseline.get("params") or {}
        if not params:
            return None
        verdict = {
            "verdict": res.get("verdict"),
            "rationale": res.get("rationale"),
            "probe_shift": payload.get("wfo_config", {}).get("probe_shift"),
            "baseline_profit_factor": baseline.get("profit_factor"),
            "shifted_profit_factor": (res.get("shifted") or {}).get("profit_factor"),
            "report": str(shift_json.relative_to(ROOT))
            if shift_json.is_relative_to(ROOT)
            else str(shift_json),
        }
        return _normalize_params(params), verdict
    return None


def load_leakage_flag(multi_json: Path, symbol: str, architecture: str) -> Any:
    if not multi_json.exists():
        return None
    payload = json.loads(multi_json.read_text(encoding="utf-8"))
    display = symbol.split("/")[0]
    arm = ARCHITECTURE_ARM_LETTER[architecture]
    cell = payload.get("cells", {}).get(display, {}).get(arm, {})
    return cell.get("leakage_flag")


def _provenance(paths: list[Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            continue
        rel = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        out.append({"path": rel, "sha256": sha256_of(path), "access": "read-only"})
    return out


def build_artifact(
    *,
    strategy_id: str,
    architecture: str,
    symbol: str,
    timeframe: str,
    report_dir: Path,
    shift_dir: Path,
) -> dict[str, Any]:
    stem = f"{symbol.replace('/', '_')}_{timeframe}"
    summary_csv = report_dir / f"wfo_comparative_summary_{stem}.csv"
    arch_json = report_dir / f"wfo_arch_compare_{stem}.json"
    multi_json = report_dir / "wfo_arch_compare_multisymbol_summary.json"
    shift_json = shift_dir / f"shift_validation_{stem}.json"

    if not summary_csv.exists():
        raise SystemExit(f"missing original WFO summary: {summary_csv}")

    df = pd.read_csv(summary_csv)
    rows = df.loc[df["architecture_key"].astype(str) == architecture]
    if rows.empty:
        raise SystemExit(
            f"{summary_csv}: no row for architecture_key={architecture!r}"
        )
    row = rows.iloc[0]

    params = load_arch_params_from_report(arch_json, architecture)
    params_source = str(arch_json.relative_to(ROOT)) if params else None
    shift_validation: dict[str, Any] = {}

    from_shift = load_arch_params_from_shift_baseline(shift_json, architecture)
    if from_shift is not None:
        shift_params, shift_validation = from_shift
        if params is None:
            params = shift_params
            params_source = (
                f"{shift_json.relative_to(ROOT)} (baseline feature_shift=0 re-run; "
                f"the original top-10 export pool did not retain this arm)"
            )

    if params is None:
        raise SystemExit(
            f"cannot determine validated parameters for {architecture!r}: not "
            f"present in {arch_json.name} and no shift-validation baseline at "
            f"{shift_json}. Run scripts/run_shift_validation.py first."
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "strategy_id": strategy_id,
        "architecture": architecture,
        "arm": ARCHITECTURE_ARM_LETTER[architecture],
        "symbol": symbol,
        "timeframe": timeframe,
        "params": params,
        "params_source": params_source,
        "oos_metrics": _row_metrics(row),
        "is_metrics": {},
        "wfo_config": dict(ORIGINAL_WFO_CONFIG, timeframe=timeframe, symbol=symbol),
        "leakage_flag": load_leakage_flag(multi_json, symbol, architecture),
        "shift_validation": shift_validation,
        "provenance": {
            "generated_by": "scripts/build_wfo_metadata.py",
            "sources": _provenance([summary_csv, arch_json, multi_json, shift_json]),
            "note": (
                "Derived read-only from the original WFO reports. The originals "
                "are never modified or overwritten."
            ),
        },
    }


def emit_config_yaml(
    *,
    stem: str,
    artifact: dict[str, Any],
    artifact_rel: str,
    out_dir: Path,
) -> Path:
    """Write a starter strategy YAML whose critical params match the artifact."""
    p = artifact["params"]
    strategy_id = artifact["strategy_id"]
    allocation = DEFAULT_ALLOCATION.get(strategy_id, 0.5)
    trail = p.get("atr_mult_trail")
    trail_line = (
        f"  atr_mult_trail: {trail}"
        if trail is not None
        else "  atr_mult_trail: null      # unused by fixed_rr"
    )
    text = f"""# {strategy_id} — live configuration
#
# GENERATED by scripts/build_wfo_metadata.py from the validated WFO artifact.
# The `indicators`, `entry`, and `exits` blocks below are the WFO-validated
# parameter set: startup compares them against `wfo_artifact` and refuses to
# run on any difference. Edit `risk` and `execution` freely; edit the validated
# parameters only together with a new WFO run and a new artifact.

strategy_id: {strategy_id}
architecture: {artifact["architecture"]}
arm: {artifact["arm"]}
symbol: {artifact["symbol"]}

# Timeframe is per-strategy, never global. This value is checked against the
# timeframe recorded in the WFO artifact at startup; a mismatch is fatal.
timeframe: "{artifact["timeframe"]}"

wfo_artifact: {artifact_rel}

description: >-
  {artifact["architecture"]} validated by walk-forward optimization on
  {artifact["symbol"]} {artifact["timeframe"]} bars.

indicators:
  donchian_period: {p["donchian_period"]}
  atr_period: {p["atr_period"]}
  adx_period: 14
  ema_period: 200
  vol_lookback: 100

entry:
  adx_threshold: {p["adx_threshold"]}
  vol_percentile_min: {p["vol_percentile_min"]}
  side: {p["side"]}

exits:
  exit_mode: {p["exit_mode"]}
  atr_mult_sl: {p["atr_mult_sl"]}
  rr: {p["rr"]}
{trail_line}
  partial_tp_fraction: 0.5

risk:
  risk_pct: 0.01              # risk per trade, fraction of allocated equity
  allocation_pct: {allocation}       # share of total portfolio equity
  max_concurrent_positions: 1
  max_position_notional_pct: 1.0

execution:
  poll_interval_s: 30.0
  ohlcv_limit: 300
  bar_history_cap: 60
  qty_precision: 4
  price_precision: 2
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build WFO metadata artifacts")
    parser.add_argument("--symbol", default="ETH/USDT")
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--shift-dir", default="reports/shift_validation")
    parser.add_argument("--out-dir", default="artifacts/wfo")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument(
        "--emit-config",
        action="store_true",
        help="also write a starter strategy YAML matching each artifact",
    )
    args = parser.parse_args(argv)

    report_dir = ROOT / args.report_dir if not Path(args.report_dir).is_absolute() else Path(args.report_dir)
    shift_dir = ROOT / args.shift_dir if not Path(args.shift_dir).is_absolute() else Path(args.shift_dir)
    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    config_dir = ROOT / args.config_dir if not Path(args.config_dir).is_absolute() else Path(args.config_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for stem, strategy_id, architecture in STRATEGIES:
        artifact = build_artifact(
            strategy_id=strategy_id,
            architecture=architecture,
            symbol=args.symbol,
            timeframe=args.timeframe,
            report_dir=report_dir,
            shift_dir=shift_dir,
        )
        path = out_dir / f"{stem}.json"
        path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}  (timeframe={artifact['timeframe']}, "
              f"params_source={artifact['params_source']})")
        if args.emit_config:
            rel = str(path.relative_to(ROOT))
            cfg = emit_config_yaml(
                stem=stem,
                artifact=artifact,
                artifact_rel=rel,
                out_dir=config_dir,
            )
            print(f"wrote {cfg.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
