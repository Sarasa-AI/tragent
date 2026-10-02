from __future__ import annotations

import json
from pathlib import Path

from scripts.analyze_strategy_correlation import (
    load_artifact_candidates,
    load_candidates,
)
from scripts.run_wfo_batch import (
    STATUS_NEEDS_REVIEW,
    STATUS_REJECTED,
    STATUS_VALIDATED,
    classify_status,
)

CLEAN_PARAMS = {
    "donchian_period": 40,
    "atr_period": 14,
    "atr_mult_sl": 2.5,
    "rr": 2.0,
    "side": "long_only",
    "adx_threshold": 20.0,
    "vol_percentile_min": 0.7,
    "exit_mode": "partial_tp",
    "atr_mult_trail": 3.0,
}

B_PARAMS = {
    "donchian_period": 40,
    "atr_period": 10,
    "atr_mult_sl": 2.0,
    "rr": 2.5,
    "side": "long_only",
    "adx_threshold": 30.0,
    "vol_percentile_min": 0.5,
    "exit_mode": "fixed_rr",
    "atr_mult_trail": 2.0,
}


def _write_batch(path: Path, results: list[dict]) -> Path:
    path.write_text(json.dumps({"results": results}), encoding="utf-8")
    return path


def test_candidate_loader_excludes_leakage_suspect_and_failed_cells(tmp_path: Path) -> None:
    batch = _write_batch(
        tmp_path / "batch.json",
        [
            {
                "symbol": "ETH/USDT",
                "arm": "c",
                "gate_pass": "PASS",
                "fixed_probe_verdict": "LEAKAGE_SUSPECT",
            },
            {
                "symbol": "ETH/USDT",
                "arm": "d",
                "gate_pass": "FAIL",
                "fixed_probe_verdict": "NO_CLEAR_LEAKAGE",
            },
        ],
    )
    candidates, excluded = load_candidates(batch, tmp_path)
    assert candidates == []
    reasons = [row["reason"] for row in excluded]
    assert any("shift probe not clean" in reason for reason in reasons)
    assert any("gate did not pass" in reason for reason in reasons)


def test_params_are_taken_from_the_batch_row(tmp_path: Path) -> None:
    """The row's own parameter set must win: it is the one that produced the
    reported metrics, and new symbols have no arch_compare export at all."""
    batch = _write_batch(
        tmp_path / "batch.json",
        [
            {
                "symbol": "LINK/USDT",
                "arm": "d",
                "gate_pass": "PASS",
                "fixed_probe_verdict": "NO_CLEAR_LEAKAGE",
                "leakage_flag": None,
                "params": CLEAN_PARAMS,
            }
        ],
    )
    candidates, excluded = load_candidates(batch, tmp_path)
    assert excluded == []
    assert len(candidates) == 1
    assert candidates[0].params.donchian_period == 40
    assert "batch_summary_row" in candidates[0].source


def test_unresolvable_params_drop_the_candidate(tmp_path: Path) -> None:
    """No parameters, no arch_compare export, no artifact ⇒ not eligible.

    A candidate is never carried forward on metrics alone.
    """
    batch = _write_batch(
        tmp_path / "batch.json",
        [
            {
                "symbol": "NOPE/USDT",
                "arm": "d",
                "gate_pass": "PASS",
                "fixed_probe_verdict": "NO_CLEAR_LEAKAGE",
                "leakage_flag": None,
            }
        ],
    )
    candidates, excluded = load_candidates(batch, tmp_path)
    assert candidates == []
    assert excluded[0]["reason"] == "winning parameter set could not be resolved"


def test_strict_policy_excludes_flagged_arm_d(tmp_path: Path) -> None:
    """Under the strict policy the WFO-efficiency heuristic binds on every arm."""
    batch = _write_batch(
        tmp_path / "batch.json",
        [
            {
                "symbol": "ETH/USDT",
                "arm": "d",
                "gate_pass": "PASS",
                "fixed_probe_verdict": "NO_CLEAR_LEAKAGE",
                "leakage_flag": "LEAKAGE_SUSPECT",
                "params": CLEAN_PARAMS,
            }
        ],
    )
    lenient, _ = load_candidates(batch, tmp_path, efficiency_flag_policy="arm_c_only")
    strict, strict_excluded = load_candidates(
        batch, tmp_path, efficiency_flag_policy="strict"
    )
    assert len(lenient) == 1
    assert strict == []
    assert "WFO-efficiency heuristic flagged" in strict_excluded[0]["reason"]


def test_arm_b_candidate_is_supported_under_historical_policy(tmp_path: Path) -> None:
    batch = _write_batch(
        tmp_path / "batch.json",
        [
            {
                "symbol": "ETH/USDT",
                "arm": "b",
                "gate_pass": "PASS",
                "fixed_probe_verdict": "NO_CLEAR_LEAKAGE",
                "leakage_flag": "LEAKAGE_SUSPECT",
                "params": B_PARAMS,
            }
        ],
    )
    candidates, excluded = load_candidates(
        batch, tmp_path, efficiency_flag_policy="arm_c_only"
    )
    strict, strict_excluded = load_candidates(
        batch, tmp_path, efficiency_flag_policy="strict"
    )
    assert excluded == []
    assert len(candidates) == 1
    assert candidates[0].architecture == "regime_fixed_rr"
    assert strict == []
    assert "WFO-efficiency heuristic flagged" in strict_excluded[0]["reason"]


def test_validated_artifact_candidate_can_supplement_batch(tmp_path: Path) -> None:
    artifact = tmp_path / "eth_arch_b.json"
    artifact.write_text(
        json.dumps(
            {
                "strategy_id": "Architecture-B-ETH",
                "architecture": "regime_fixed_rr",
                "arm": "b",
                "symbol": "ETH/USDT",
                "timeframe": "4h",
                "deployment_status": "VALIDATED",
                "params": B_PARAMS,
                "oos_metrics": {
                    "total_trades": 31,
                    "win_rate": 0.4838709677419355,
                    "expectancy_r": 0.6815236995318631,
                    "max_drawdown_pct": 6.346976294906059,
                    "profit_factor": 2.3131320286504433,
                    "wfo_efficiency": 1.2752577273744585,
                    "stability_frac": 0.8,
                },
                "leakage_flag": "LEAKAGE_SUSPECT",
                "shift_validation": {"verdict": "NO_CLEAR_LEAKAGE"},
            }
        ),
        encoding="utf-8",
    )

    candidates, excluded = load_artifact_candidates(
        [artifact], efficiency_flag_policy="arm_c_only"
    )
    strict, strict_excluded = load_artifact_candidates(
        [artifact], efficiency_flag_policy="strict"
    )

    assert excluded == []
    assert len(candidates) == 1
    assert candidates[0].key == "ETH/USDT::regime_fixed_rr"
    assert candidates[0].metrics["n_oos_trades"] == 31
    assert strict == []
    assert "WFO-efficiency heuristic flagged" in strict_excluded[0]["reason"]


def test_policy_never_admits_extra_candidates(tmp_path: Path) -> None:
    """The strict policy must be a subset of the lenient one, never a superset."""
    batch = _write_batch(
        tmp_path / "batch.json",
        [
            {
                "symbol": "BTC/USDT",
                "arm": "d",
                "gate_pass": "PASS",
                "fixed_probe_verdict": "NO_CLEAR_LEAKAGE",
                "leakage_flag": None,
                "params": CLEAN_PARAMS,
            },
            {
                "symbol": "ETH/USDT",
                "arm": "d",
                "gate_pass": "PASS",
                "fixed_probe_verdict": "NO_CLEAR_LEAKAGE",
                "leakage_flag": "LEAKAGE_SUSPECT",
                "params": CLEAN_PARAMS,
            },
            {
                "symbol": "SOL/USDT",
                "arm": "c",
                "gate_pass": "PASS",
                "fixed_probe_verdict": "NO_CLEAR_LEAKAGE",
                "leakage_flag": None,
                "params": {**CLEAN_PARAMS, "exit_mode": "chandelier"},
            },
        ],
    )
    lenient, _ = load_candidates(batch, tmp_path, efficiency_flag_policy="arm_c_only")
    strict, _ = load_candidates(batch, tmp_path, efficiency_flag_policy="strict")
    lenient_keys = {candidate.key for candidate in lenient}
    strict_keys = {candidate.key for candidate in strict}
    assert strict_keys <= lenient_keys


# --------------------------------------------------------------------------
# Portfolio-expansion status classification
# --------------------------------------------------------------------------


def test_clean_combination_is_validated() -> None:
    status, reasons = classify_status(
        gate_pass="PASS",
        leakage_flag=None,
        fixed_probe_verdict="NO_CLEAR_LEAKAGE",
        shift_verdict="NO_CLEAR_LEAKAGE",
    )
    assert status == STATUS_VALIDATED
    assert reasons == []


def test_gate_failure_is_rejected_not_reviewed() -> None:
    status, reasons = classify_status(
        gate_pass="FAIL",
        leakage_flag=None,
        fixed_probe_verdict="NO_CLEAR_LEAKAGE",
        shift_verdict="NO_CLEAR_LEAKAGE",
    )
    assert status == STATUS_REJECTED
    assert reasons == ["ordinary WFO gate did not pass"]


def test_efficiency_flag_alone_forces_needs_review() -> None:
    """A gate pass flagged only by the WFO-efficiency heuristic is provisional."""
    status, reasons = classify_status(
        gate_pass="PASS",
        leakage_flag="LEAKAGE_SUSPECT",
        fixed_probe_verdict="NO_CLEAR_LEAKAGE",
        shift_verdict="NO_CLEAR_LEAKAGE",
    )
    assert status == STATUS_NEEDS_REVIEW
    assert "WFO-efficiency heuristic flagged LEAKAGE_SUSPECT" in reasons


def test_shift_probe_flag_alone_forces_needs_review() -> None:
    status, reasons = classify_status(
        gate_pass="PASS",
        leakage_flag=None,
        fixed_probe_verdict="LEAKAGE_SUSPECT",
        shift_verdict="LEAKAGE_SUSPECT",
    )
    assert status == STATUS_NEEDS_REVIEW
    assert any("fixed-parameter shift probe" in reason for reason in reasons)


def test_missing_shift_evidence_is_not_treated_as_clean() -> None:
    """Absent evidence must never be read as a clean result."""
    status, reasons = classify_status(
        gate_pass="PASS",
        leakage_flag=None,
        fixed_probe_verdict=None,
        shift_verdict=None,
    )
    assert status == STATUS_NEEDS_REVIEW
    assert any("no verdict" in reason for reason in reasons)


def test_confirmed_leakage_is_surfaced_verbatim() -> None:
    status, reasons = classify_status(
        gate_pass="PASS",
        leakage_flag="LEAKAGE_SUSPECT",
        fixed_probe_verdict="LEAKAGE_CONFIRMED",
        shift_verdict="LEAKAGE_CONFIRMED",
    )
    assert status == STATUS_NEEDS_REVIEW
    assert any("LEAKAGE_CONFIRMED" in reason for reason in reasons)


def test_batch_runner_is_locked_to_4h() -> None:
    source = Path("scripts/run_wfo_batch.py").read_text(encoding="utf-8")
    assert "if args.timeframe != TIMEFRAME" in source
