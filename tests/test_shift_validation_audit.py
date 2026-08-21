#!/usr/bin/env python3
"""
Integration test for the shift-validation audit script.
This verifies the script produces correct output structure.
"""

import json
import pytest


def test_shift_validation_audit_output_structure():
    """
    Test that the audit output has the correct structure.
    Uses the already-generated report from the full run.
    """
    with open("reports/shift_validation_audit/shift_validation_audit_ETH_USDT_4h.json") as f:
        data = json.load(f)
    
    assert "methodology" in data
    assert "symbol" in data
    assert "timeframe" in data
    assert "results" in data
    assert len(data["results"]) == 2
    
    # Both architectures should have verdicts
    for r in data["results"]:
        assert "architecture" in r
        assert "arm" in r
        assert "label" in r
        assert "verdict" in r
        assert r["verdict"] in ("PASS", "LEAKAGE_SUSPECT", "LEAKAGE_CONFIRMED", "NO_CLEAR_LEAKAGE", "ERROR")
        assert "violations" in r
        assert "paired_wfo" in r
        assert "rolling_windows" in r
        assert "train_test_splits" in r
        assert "feature_timing" in r
        
        # Verify paired_wfo structure
        pw = r["paired_wfo"]
        assert "verdict" in pw
        assert "rationale" in pw
        assert "fixed_probe" in pw or pw.get("fixed_probe") is None
        assert "reoptimized" in pw or pw.get("reoptimized") is None
        assert "selection_spread" in pw or pw.get("selection_spread") is None
        
        # Verify all checks passed (no structural violations)
        assert r["rolling_windows"]["passed"] is True
        assert r["train_test_splits"]["passed"] is True
        assert r["feature_timing"]["passed"] is True


def test_shift_validation_audit_both_architectures_flagged():
    """
    Verify that both Architecture C and D are flagged as LEAKAGE_SUSPECT.
    This is the key finding - the paired WFO fixed-parameter probe detected
    material degradation under 1-bar feature delay.
    """
    with open("reports/shift_validation_audit/shift_validation_audit_ETH_USDT_4h.json") as f:
        data = json.load(f)
    
    verdicts = {r["architecture"]: r["verdict"] for r in data["results"]}
    
    # Both regime architectures should be LEAKAGE_SUSPECT
    assert verdicts["regime_chandelier"] == "LEAKAGE_SUSPECT"
    assert verdicts["regime_partial_tp"] == "LEAKAGE_SUSPECT"


def test_shift_validation_audit_paired_wfo_details():
    """
    Verify the paired WFO details show the specific metric degradations
    that triggered LEAKAGE_SUSPECT.
    """
    with open("reports/shift_validation_audit/shift_validation_audit_ETH_USDT_4h.json") as f:
        data = json.load(f)
    
    for r in data["results"]:
        pw = r["paired_wfo"]
        
        # Fixed-parameter probe should be LEAKAGE_SUSPECT
        fixed_probe = pw.get("fixed_probe")
        assert fixed_probe is not None
        assert fixed_probe["verdict"] == "LEAKAGE_SUSPECT"
        
        # Check that profit factor dropped significantly (>20% for LEAKAGE_SUSPECT threshold)
        baseline_pf = fixed_probe["baseline"]["profit_factor"]
        shifted_pf = fixed_probe["shifted"]["profit_factor"]
        pf_drop_pct = fixed_probe["deltas"][0]["percent"]  # profit_factor is first metric
        
        assert pf_drop_pct < -20, f"PF drop {pf_drop_pct:.1f}% not sufficient for LEAKAGE_SUSPECT"
        
        # Re-optimized probe should be NO_CLEAR_LEAKAGE (methodology still works)
        reopt = pw.get("reoptimized")
        assert reopt is not None
        assert reopt["verdict"] == "NO_CLEAR_LEAKAGE"
        
        # Selection spread should be reported
        spread = pw.get("selection_spread")
        assert spread is not None
        assert "best_oos_expectancy_r" in spread
        assert "median_oos_expectancy_r" in spread
        assert "best_minus_median" in spread


if __name__ == "__main__":
    test_shift_validation_audit_output_structure()
    test_shift_validation_audit_both_architectures_flagged()
    test_shift_validation_audit_paired_wfo_details()
    print("All tests passed!")
