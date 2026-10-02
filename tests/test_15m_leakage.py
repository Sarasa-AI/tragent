"""Leakage classification and status policy for the 15m track.

Two things are pinned here, and they are the two most consequential pieces of
judgment in the whole pipeline:

1. :func:`architectures_15m.leakage.classify_leakage` — the rule order that turns
   a baseline/shifted metric pair into a verdict. Rule *order* matters as much as
   the thresholds: a confirmed collapse must be reported as confirmed even when a
   later, milder rule would also match.
2. :func:`scripts.run_wfo_batch_15m.classify_status_15m` — the policy that decides
   VALIDATED / REJECTED / NEEDS_REVIEW. The tests below encode the project's
   non-negotiable rule in executable form: **missing evidence is not clean
   evidence**, and a flag from *either* independent leakage signal is enough to
   withhold validation.

Thresholds are asserted against their literal expected values rather than read
back from the object under test. Reading them back would make the test pass
automatically if someone loosened a threshold, which is precisely the change these
tests exist to catch.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from architectures_15m.leakage import (
    FixedParamProbe15m,
    ReoptimizedProbe15m,
    classify_leakage,
    combine_verdicts,
)
from architectures_15m.thresholds import (
    LEAKAGE,
    LEAKAGE_CONFIRMED,
    LEAKAGE_SUSPECT,
    NO_CLEAR_LEAKAGE,
    LeakageThresholds15m,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_batch_module() -> Any:
    """Import ``scripts/run_wfo_batch_15m.py`` by path.

    ``scripts/`` is not an importable package, so the module is loaded from its
    file the way the 4h script's own tests reach theirs.
    """
    name = "run_wfo_batch_15m"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "run_wfo_batch_15m.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _probe_metrics(**overrides: float) -> dict[str, float]:
    base = {
        "n_trades": 400.0,
        "win_rate": 0.45,
        "profit_factor": 1.60,
        "expectancy_r": 0.12,
        "max_drawdown_pct": 14.0,
        "total_return_pct": 55.0,
        "trades_per_day": 1.3,
        "stability_frac": 0.8,
        "wfo_efficiency": 0.7,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------


def test_leakage_thresholds_match_the_4h_values_exactly() -> None:
    """Copied verbatim from the 4h track, and pinned so a drift is visible.

    The two tracks must classify leakage identically; a silent divergence would
    make the two sets of verdicts incomparable.
    """
    assert LEAKAGE.pf_collapse_to == 1.05
    assert LEAKAGE.pf_baseline_floor == 1.30
    assert LEAKAGE.pf_drop_confirm == 0.50
    assert LEAKAGE.pf_drop_suspect == 0.20
    assert LEAKAGE.win_rate_drop_suspect == 0.15
    assert LEAKAGE.expectancy_floor == 0.0


def test_leakage_thresholds_are_frozen() -> None:
    """No code path may mutate the thresholds at runtime."""
    with pytest.raises(Exception):
        LEAKAGE.pf_drop_confirm = 0.9  # type: ignore[misc]


def test_leakage_thresholds_are_a_distinct_instance_from_the_4h_object() -> None:
    from engine.validation import leakage as engine_leakage

    assert not isinstance(LEAKAGE, engine_leakage.LeakageThresholds)
    assert isinstance(LEAKAGE, LeakageThresholds15m)


# ---------------------------------------------------------------------------
# classify_leakage
# ---------------------------------------------------------------------------


def test_no_baseline_candidate_is_inconclusive_not_clean() -> None:
    """Nothing to compare — the rationale must say the run is inconclusive."""
    verdict, rationale = classify_leakage(None, _probe_metrics())
    assert verdict == NO_CLEAR_LEAKAGE
    assert "inconclusive" in rationale


def test_shifted_run_producing_nothing_is_confirmed_leakage() -> None:
    """The strongest possible signal: the whole pool needed the same-bar bar."""
    verdict, rationale = classify_leakage(_probe_metrics(), None)
    assert verdict == LEAKAGE_CONFIRMED
    assert "no surviving candidate" in rationale


def test_expectancy_falling_to_zero_is_confirmed() -> None:
    verdict, _ = classify_leakage(
        _probe_metrics(expectancy_r=0.20), _probe_metrics(expectancy_r=0.0)
    )
    assert verdict == LEAKAGE_CONFIRMED


def test_expectancy_going_negative_is_confirmed() -> None:
    verdict, _ = classify_leakage(
        _probe_metrics(expectancy_r=0.20), _probe_metrics(expectancy_r=-0.05)
    )
    assert verdict == LEAKAGE_CONFIRMED


def test_non_positive_baseline_expectancy_does_not_trigger_the_floor_rule() -> None:
    """The rule requires the baseline to have had an edge to lose."""
    verdict, _ = classify_leakage(
        _probe_metrics(expectancy_r=-0.01, profit_factor=1.0),
        _probe_metrics(expectancy_r=-0.02, profit_factor=0.98),
    )
    assert verdict != LEAKAGE_CONFIRMED


def test_profit_factor_collapse_from_a_real_baseline_is_confirmed() -> None:
    verdict, rationale = classify_leakage(
        _probe_metrics(profit_factor=1.80),
        _probe_metrics(profit_factor=1.00, expectancy_r=0.01),
    )
    assert verdict == LEAKAGE_CONFIRMED
    assert "collapsed" in rationale


def test_profit_factor_collapse_needs_a_baseline_above_the_floor() -> None:
    """A baseline PF of 1.2 was never much of an edge; its loss is not evidence.

    Without this guard, every marginal strategy would be labelled LEAKAGE_CONFIRMED
    for the ordinary reason that a weak edge is fragile.
    """
    verdict, _ = classify_leakage(
        _probe_metrics(profit_factor=1.20, expectancy_r=0.05),
        _probe_metrics(profit_factor=1.04, expectancy_r=0.01),
    )
    assert verdict != LEAKAGE_CONFIRMED


def test_half_the_profit_factor_lost_is_confirmed() -> None:
    verdict, rationale = classify_leakage(
        _probe_metrics(profit_factor=3.00),
        _probe_metrics(profit_factor=1.50, expectancy_r=0.05),
    )
    assert verdict == LEAKAGE_CONFIRMED
    assert "50" in rationale or "lost" in rationale


def test_a_quarter_of_the_profit_factor_lost_is_suspect() -> None:
    verdict, rationale = classify_leakage(
        _probe_metrics(profit_factor=2.00),
        _probe_metrics(profit_factor=1.50, expectancy_r=0.08),
    )
    assert verdict == LEAKAGE_SUSPECT
    assert "profit factor" in rationale


def test_win_rate_collapse_alone_is_suspect() -> None:
    verdict, rationale = classify_leakage(
        _probe_metrics(win_rate=0.50),
        _probe_metrics(win_rate=0.40, expectancy_r=0.10),
    )
    assert verdict == LEAKAGE_SUSPECT
    assert "win rate" in rationale


def test_stable_metrics_are_clean() -> None:
    verdict, rationale = classify_leakage(
        _probe_metrics(profit_factor=1.60, win_rate=0.45),
        _probe_metrics(profit_factor=1.55, win_rate=0.44),
    )
    assert verdict == NO_CLEAR_LEAKAGE
    assert "held up" in rationale


def test_improvement_under_the_delay_is_clean() -> None:
    """A shifted run that does *better* is not leakage; it is noise."""
    verdict, _ = classify_leakage(
        _probe_metrics(profit_factor=1.40),
        _probe_metrics(profit_factor=1.55),
    )
    assert verdict == NO_CLEAR_LEAKAGE


def test_confirmation_wins_over_suspicion_when_both_rules_match() -> None:
    """Rule order: a collapse that also trips the suspect rule reports confirmed."""
    verdict, _ = classify_leakage(
        _probe_metrics(profit_factor=2.00, win_rate=0.50),
        _probe_metrics(profit_factor=0.90, win_rate=0.30, expectancy_r=0.01),
    )
    assert verdict == LEAKAGE_CONFIRMED


def test_infinite_profit_factor_does_not_crash_the_classifier() -> None:
    """A fold with no losing trades yields PF = inf; the ratio is then undefined."""
    verdict, _ = classify_leakage(
        _probe_metrics(profit_factor=math.inf),
        _probe_metrics(profit_factor=1.50, expectancy_r=0.08),
    )
    assert verdict in {NO_CLEAR_LEAKAGE, LEAKAGE_SUSPECT, LEAKAGE_CONFIRMED}

    verdict, _ = classify_leakage(
        _probe_metrics(profit_factor=1.50),
        _probe_metrics(profit_factor=math.inf),
    )
    assert verdict == NO_CLEAR_LEAKAGE


def test_zero_baseline_win_rate_does_not_divide_by_zero() -> None:
    verdict, _ = classify_leakage(
        _probe_metrics(win_rate=0.0, profit_factor=1.35, expectancy_r=0.05),
        _probe_metrics(win_rate=0.0, profit_factor=1.34, expectancy_r=0.05),
    )
    assert verdict == NO_CLEAR_LEAKAGE


def test_classify_leakage_accepts_custom_thresholds_without_mutating_defaults() -> None:
    strict = LeakageThresholds15m(pf_drop_suspect=0.01)
    verdict, _ = classify_leakage(
        _probe_metrics(profit_factor=1.60),
        _probe_metrics(profit_factor=1.55),
        strict,
    )
    assert verdict == LEAKAGE_SUSPECT
    assert LEAKAGE.pf_drop_suspect == 0.20, "the shared default object was mutated"


# ---------------------------------------------------------------------------
# combine_verdicts
# ---------------------------------------------------------------------------


def _fixed(verdict: str) -> FixedParamProbe15m:
    return FixedParamProbe15m(
        params={},
        baseline=_probe_metrics(),
        shifted=_probe_metrics(),
        deltas=[],
        verdict=verdict,
        rationale=f"fixed says {verdict}",
    )


def _reopt(verdict: str) -> ReoptimizedProbe15m:
    return ReoptimizedProbe15m(
        baseline=_probe_metrics(),
        shifted=_probe_metrics(),
        baseline_params={},
        shifted_params={},
        deltas=[],
        verdict=verdict,
        rationale=f"reopt says {verdict}",
        params_changed=False,
    )


@pytest.mark.parametrize(
    "fixed_verdict,reopt_verdict,expected",
    [
        (NO_CLEAR_LEAKAGE, NO_CLEAR_LEAKAGE, NO_CLEAR_LEAKAGE),
        (NO_CLEAR_LEAKAGE, LEAKAGE_SUSPECT, LEAKAGE_SUSPECT),
        (NO_CLEAR_LEAKAGE, LEAKAGE_CONFIRMED, LEAKAGE_CONFIRMED),
        (LEAKAGE_SUSPECT, NO_CLEAR_LEAKAGE, LEAKAGE_SUSPECT),
        (LEAKAGE_SUSPECT, LEAKAGE_CONFIRMED, LEAKAGE_CONFIRMED),
        (LEAKAGE_CONFIRMED, NO_CLEAR_LEAKAGE, LEAKAGE_CONFIRMED),
        (LEAKAGE_CONFIRMED, LEAKAGE_SUSPECT, LEAKAGE_CONFIRMED),
    ],
)
def test_reoptimized_probe_can_only_escalate(
    fixed_verdict: str, reopt_verdict: str, expected: str
) -> None:
    """The weaker probe may raise the alarm but never lower it.

    A clean re-optimization proves the pipeline can find *something* under the
    delay, not that the configuration under review was honest.
    """
    verdict, _ = combine_verdicts(_fixed(fixed_verdict), _reopt(reopt_verdict))
    assert verdict == expected


def test_fixed_probe_alone_is_decisive() -> None:
    verdict, rationale = combine_verdicts(_fixed(LEAKAGE_SUSPECT), None)
    assert verdict == LEAKAGE_SUSPECT
    assert "decisive" in rationale


def test_missing_fixed_probe_falls_back_with_an_explicit_caveat() -> None:
    verdict, rationale = combine_verdicts(None, _reopt(LEAKAGE_SUSPECT))
    assert verdict == LEAKAGE_SUSPECT
    assert "weaker" in rationale


def test_no_probes_at_all_says_so() -> None:
    verdict, rationale = combine_verdicts(None, None)
    assert verdict == NO_CLEAR_LEAKAGE
    assert "inconclusive" in rationale


# ---------------------------------------------------------------------------
# Status policy
# ---------------------------------------------------------------------------


def test_status_validated_requires_a_clean_sweep() -> None:
    module = _load_batch_module()
    status, reasons = module.classify_status_15m(
        gate_pass="PASS",
        leakage_flag=None,
        fixed_probe_verdict=NO_CLEAR_LEAKAGE,
        shift_verdict=NO_CLEAR_LEAKAGE,
    )
    assert status == module.STATUS_VALIDATED
    assert reasons == []


def test_gate_failure_is_rejected_regardless_of_probe_results() -> None:
    module = _load_batch_module()
    status, reasons = module.classify_status_15m(
        gate_pass="FAIL",
        leakage_flag=None,
        fixed_probe_verdict=NO_CLEAR_LEAKAGE,
        shift_verdict=NO_CLEAR_LEAKAGE,
    )
    assert status == module.STATUS_REJECTED
    assert reasons


def test_efficiency_heuristic_alone_forces_review() -> None:
    """Either independent signal is sufficient to withhold validation.

    This is the rule that would demote a strategy carrying a LEAKAGE_SUSPECT
    efficiency flag even when its shift probe is clean.
    """
    module = _load_batch_module()
    status, reasons = module.classify_status_15m(
        gate_pass="PASS",
        leakage_flag=LEAKAGE_SUSPECT,
        fixed_probe_verdict=NO_CLEAR_LEAKAGE,
        shift_verdict=NO_CLEAR_LEAKAGE,
    )
    assert status == module.STATUS_NEEDS_REVIEW
    assert any("efficiency" in reason for reason in reasons)


def test_shift_probe_alone_forces_review() -> None:
    module = _load_batch_module()
    status, reasons = module.classify_status_15m(
        gate_pass="PASS",
        leakage_flag=None,
        fixed_probe_verdict=LEAKAGE_SUSPECT,
        shift_verdict=LEAKAGE_SUSPECT,
    )
    assert status == module.STATUS_NEEDS_REVIEW
    assert reasons


def test_missing_shift_evidence_is_not_treated_as_clean() -> None:
    """A crashed probe must never be read as a pass.

    This is the failure mode the whole policy exists to prevent: the batch script
    degrades a probe exception to *absent* evidence, and absent evidence must land
    in NEEDS_REVIEW, not VALIDATED.
    """
    module = _load_batch_module()
    status, reasons = module.classify_status_15m(
        gate_pass="PASS",
        leakage_flag=None,
        fixed_probe_verdict=None,
        shift_verdict=None,
    )
    assert status == module.STATUS_NEEDS_REVIEW
    assert any("no verdict" in reason or "missing" in reason for reason in reasons)


def test_confirmed_leakage_never_validates() -> None:
    module = _load_batch_module()
    status, _ = module.classify_status_15m(
        gate_pass="PASS",
        leakage_flag=None,
        fixed_probe_verdict=LEAKAGE_CONFIRMED,
        shift_verdict=LEAKAGE_CONFIRMED,
    )
    assert status == module.STATUS_NEEDS_REVIEW


def test_status_categories_are_disjoint() -> None:
    module = _load_batch_module()
    labels = {
        module.STATUS_VALIDATED,
        module.STATUS_REJECTED,
        module.STATUS_NEEDS_REVIEW,
    }
    assert len(labels) == 3


def test_efficiency_flag_fires_above_one_and_not_at_one() -> None:
    module = _load_batch_module()
    assert module._leakage_flag(1.0001) == LEAKAGE_SUSPECT
    assert module._leakage_flag(1.0) is None
    assert module._leakage_flag(0.7) is None
    assert module._leakage_flag(float("nan")) is None
    assert module._leakage_flag(None) is None


def test_batch_script_exposes_only_the_two_pilot_symbols() -> None:
    """Scope discipline: widening the pilot must be a code change, not a flag."""
    module = _load_batch_module()
    assert sorted(module.SYMBOLS_15M) == ["BTC/USDT", "ETH/USDT"]


def test_sensitivity_multipliers_include_a_stress_case() -> None:
    module = _load_batch_module()
    assert module.SENSITIVITY_MULTIPLIERS[0] == 1.0
    assert max(module.SENSITIVITY_MULTIPLIERS) >= 3.0
