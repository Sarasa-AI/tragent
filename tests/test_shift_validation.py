"""Leakage-verdict classification tests.

``classify_leakage`` is the function that turns a paired before/after metric
bundle into ``LEAKAGE_CONFIRMED`` / ``LEAKAGE_SUSPECT`` / ``NO_CLEAR_LEAKAGE``.
It is the conclusion of the whole shift-validation exercise, so its cut points
are pinned here rather than left to inspection of a report.
"""

from __future__ import annotations

import math

import pytest

from engine.validation import (
    LEAKAGE_CONFIRMED,
    LEAKAGE_SUSPECT,
    NO_CLEAR_LEAKAGE,
    LeakageThresholds,
    ShiftMetrics,
    classify_leakage,
    format_shift_report,
    metric_deltas,
)
from engine.validation.leakage import REPORT_METRICS, ArchitectureShiftResult


def metrics(
    *,
    feature_shift: int = 0,
    profit_factor: float = 2.0,
    win_rate: float = 0.5,
    expectancy_r: float = 0.5,
    n_trades: int = 40,
    max_drawdown_pct: float = 8.0,
    total_return_pct: float = 30.0,
    sharpe_ratio: float = 1.2,
    wfo_efficiency: float = 0.9,
) -> ShiftMetrics:
    return ShiftMetrics(
        feature_shift=feature_shift,
        n_trades=n_trades,
        win_rate=win_rate,
        profit_factor=profit_factor,
        expectancy_r=expectancy_r,
        max_drawdown_pct=max_drawdown_pct,
        total_return_pct=total_return_pct,
        sharpe_ratio=sharpe_ratio,
        wfo_efficiency=wfo_efficiency,
        stability_frac=0.8,
        is_expectancy_r=0.4,
        is_n_trades=400,
        is_profit_factor=1.8,
        flag="ROBUST",
        params={"donchian_period": 30},
    )


# ---------------------------------------------------------------------------
# LEAKAGE_CONFIRMED
# ---------------------------------------------------------------------------


def test_pf_collapse_to_breakeven_is_confirmed() -> None:
    """The scenario the brief calls out: PF 2.65 → ~1.0 is proof, not a warning."""
    verdict, rationale = classify_leakage(
        metrics(profit_factor=2.65),
        metrics(feature_shift=1, profit_factor=1.0, expectancy_r=0.01),
    )
    assert verdict == LEAKAGE_CONFIRMED
    assert "collapsed" in rationale


def test_pf_below_one_is_confirmed() -> None:
    verdict, _ = classify_leakage(
        metrics(profit_factor=2.32),
        metrics(feature_shift=1, profit_factor=0.85, expectancy_r=0.02),
    )
    assert verdict == LEAKAGE_CONFIRMED


def test_expectancy_flipping_non_positive_is_confirmed() -> None:
    verdict, rationale = classify_leakage(
        metrics(expectancy_r=0.81),
        metrics(feature_shift=1, expectancy_r=-0.05, profit_factor=1.9),
    )
    assert verdict == LEAKAGE_CONFIRMED
    assert "expectancy" in rationale


def test_pf_halved_is_confirmed_even_when_still_profitable() -> None:
    verdict, rationale = classify_leakage(
        metrics(profit_factor=2.60),
        metrics(feature_shift=1, profit_factor=1.25, expectancy_r=0.1),
    )
    assert verdict == LEAKAGE_CONFIRMED
    assert "%" in rationale


def test_no_surviving_shifted_candidate_is_confirmed() -> None:
    verdict, rationale = classify_leakage(metrics(), None)
    assert verdict == LEAKAGE_CONFIRMED
    assert "no surviving candidate" in rationale


# ---------------------------------------------------------------------------
# LEAKAGE_SUSPECT
# ---------------------------------------------------------------------------


def test_moderate_pf_degradation_is_suspect() -> None:
    verdict, rationale = classify_leakage(
        metrics(profit_factor=2.00),
        metrics(feature_shift=1, profit_factor=1.55, expectancy_r=0.3),
    )
    assert verdict == LEAKAGE_SUSPECT
    assert "profit factor" in rationale


def test_win_rate_degradation_alone_is_suspect() -> None:
    verdict, rationale = classify_leakage(
        metrics(profit_factor=2.00, win_rate=0.625),
        metrics(
            feature_shift=1, profit_factor=1.95, win_rate=0.50, expectancy_r=0.4
        ),
    )
    assert verdict == LEAKAGE_SUSPECT
    assert "win rate" in rationale


# ---------------------------------------------------------------------------
# NO_CLEAR_LEAKAGE
# ---------------------------------------------------------------------------


def test_graceful_degradation_is_not_leakage() -> None:
    verdict, _ = classify_leakage(
        metrics(profit_factor=2.00, win_rate=0.50),
        metrics(
            feature_shift=1, profit_factor=1.90, win_rate=0.48, expectancy_r=0.45
        ),
    )
    assert verdict == NO_CLEAR_LEAKAGE


def test_improvement_is_not_leakage() -> None:
    verdict, _ = classify_leakage(
        metrics(profit_factor=1.80),
        metrics(feature_shift=1, profit_factor=1.95, expectancy_r=0.6),
    )
    assert verdict == NO_CLEAR_LEAKAGE


def test_missing_baseline_is_inconclusive_not_a_verdict() -> None:
    verdict, rationale = classify_leakage(None, metrics(feature_shift=1))
    assert verdict == NO_CLEAR_LEAKAGE
    assert "inconclusive" in rationale


def test_thresholds_are_configurable() -> None:
    strict = LeakageThresholds(pf_drop_suspect=0.01)
    verdict, _ = classify_leakage(
        metrics(profit_factor=2.00),
        metrics(feature_shift=1, profit_factor=1.95, expectancy_r=0.45),
        strict,
    )
    assert verdict == LEAKAGE_SUSPECT


# ---------------------------------------------------------------------------
# deltas + report formatting
# ---------------------------------------------------------------------------


def test_metric_deltas_cover_every_reported_metric() -> None:
    deltas = metric_deltas(metrics(), metrics(feature_shift=1))
    assert [d.metric for d in deltas] == list(REPORT_METRICS)
    for name in ("profit_factor", "win_rate", "total_return_pct", "max_drawdown_pct",
                 "n_trades", "sharpe_ratio"):
        assert name in REPORT_METRICS


def test_metric_deltas_compute_absolute_and_percent() -> None:
    deltas = {
        d.metric: d
        for d in metric_deltas(
            metrics(profit_factor=2.0), metrics(feature_shift=1, profit_factor=1.0)
        )
    }
    pf = deltas["profit_factor"]
    assert pf.absolute == pytest.approx(-1.0)
    assert pf.percent == pytest.approx(-50.0)


def test_metric_deltas_tolerate_missing_arm() -> None:
    deltas = metric_deltas(metrics(), None)
    assert all(d.shifted is None and d.absolute is None for d in deltas)


def test_metric_deltas_handle_non_finite() -> None:
    deltas = {
        d.metric: d
        for d in metric_deltas(
            metrics(profit_factor=math.inf),
            metrics(feature_shift=1, profit_factor=1.0),
        )
    }
    assert deltas["profit_factor"].absolute is None


def _result(verdict: str) -> ArchitectureShiftResult:
    base = metrics(profit_factor=2.65)
    shifted = metrics(feature_shift=1, profit_factor=0.98, expectancy_r=-0.01)
    return ArchitectureShiftResult(
        architecture="regime_partial_tp",
        arm="d",
        label="d) Donchian ATR + Regime + Partial TP",
        symbol="ETH/USDT",
        timeframe="4h",
        bars=17956,
        baseline=base,
        shifted=shifted,
        deltas=metric_deltas(base, shifted),
        verdict=verdict,
        rationale="test",
        stored_artifact={"profit_factor": 2.65, "leakage_flag": "LEAKAGE_SUSPECT"},
    )


def test_format_shift_report_includes_verdict_and_metrics() -> None:
    text = format_shift_report([_result(LEAKAGE_CONFIRMED)])
    assert "LEAKAGE_CONFIRMED" in text
    assert "Profit Factor (OOS)" in text
    assert "Win Rate (OOS)" in text
    assert "Total Return %" in text
    assert "Max Drawdown %" in text
    assert "Trade Count (OOS)" in text
    assert "Sharpe Ratio" in text
    assert "ETH/USDT" in text
    assert "4h" in text


def test_result_as_dict_is_json_shaped() -> None:
    payload = _result(LEAKAGE_SUSPECT).as_dict()
    assert payload["verdict"] == LEAKAGE_SUSPECT
    assert payload["baseline"]["profit_factor"] == pytest.approx(2.65)
    assert payload["shifted"]["feature_shift"] == 1
    assert isinstance(payload["deltas"], list)
