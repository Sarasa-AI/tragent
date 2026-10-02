"""Shift-validation leakage probe for the 15m architecture.

Methodology is identical to the 4h track (``engine/validation/leakage.py``);
only the code is separate. Two probes run on the same bars and both are reported:

**Probe 1 — fixed parameters (isolates leakage).** The winning parameter set is
evaluated across the OOS folds twice, at ``feature_shift=0`` and
``feature_shift=1``. Nothing is re-selected, so the one-bar delay is the only
variable and any metric change is attributable to feature timing alone. This
probe **dominates** the verdict.

**Probe 2 — re-optimized (tests the methodology).** The full grid search runs
twice, once per shift, each free to pick its own winner. This asks whether the
pipeline can still find *an* edge with delayed features — a weaker leakage test,
because re-optimization can find a different parameter set that works and thereby
mask a leak in the original one.

Verdict thresholds live in ``architectures_15m.thresholds.LeakageThresholds15m``
and are copied verbatim from the 4h values, so a 15m result and a 4h result
carrying the same verdict mean the same thing.

Known confound — ``wfo_efficiency > 1``
---------------------------------------
Carried over unchanged from the 4h analysis, because the 15m pipeline inherits
the same ranking rule. ``walk_forward_optimize_15m`` ranks its final pool by OOS
expectancy, so the winner's OOS metric is a maximum over the shortlist and is
optimistically biased *by construction* — with or without leakage. If efficiency
stays above 1 after the shift, selection-on-the-test-set is the better
explanation, and ``SelectionSpread15m`` is what quantifies it. The heuristic is
still reported and still counts against a candidate: two independent signals,
both of which must be clean.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from architectures_15m.costs import DEFAULT_COSTS, CostModel15m
from architectures_15m.features import LEAKAGE_PROBE_SHIFT, NO_SHIFT
from architectures_15m.thresholds import (
    DEFAULT_N_FOLDS,
    DEFAULT_STAGE_TOP,
    DEFAULT_WF_SPLIT,
    GATE,
    LEAKAGE,
    LEAKAGE_CONFIRMED,
    LEAKAGE_SUSPECT,
    NO_CLEAR_LEAKAGE,
    GateThresholds15m,
    LeakageThresholds15m,
)
from architectures_15m.wfo import (
    Candidate15m,
    WfoRun15m,
    evaluate_fixed_params,
    walk_forward_optimize_15m,
)

_PROBE_METRICS = (
    "n_trades",
    "win_rate",
    "profit_factor",
    "expectancy_r",
    "max_drawdown_pct",
    "total_return_pct",
    "trades_per_day",
)


@dataclass(frozen=True)
class MetricDelta15m:
    """Original → shifted change for one metric."""

    metric: str
    original: float | None
    shifted: float | None
    absolute: float | None
    percent: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _delta(metric: str, original: float | None, shifted: float | None) -> MetricDelta15m:
    absolute: float | None = None
    percent: float | None = None
    if original is not None and shifted is not None:
        if math.isfinite(original) and math.isfinite(shifted):
            absolute = shifted - original
            if original != 0.0:
                percent = (shifted - original) / abs(original) * 100.0
    return MetricDelta15m(
        metric=metric, original=original, shifted=shifted, absolute=absolute, percent=percent
    )


def _probe_metrics(candidate: Candidate15m | None) -> dict[str, float] | None:
    if candidate is None:
        return None
    values = candidate.test.to_dict()
    picked = {name: float(values[name]) for name in _PROBE_METRICS}
    picked["stability_frac"] = float(candidate.stability_frac)
    picked["wfo_efficiency"] = float(candidate.wfo_efficiency)
    picked["is_expectancy_r"] = float(candidate.train.expectancy_r)
    picked["is_profit_factor"] = float(candidate.train.profit_factor)
    return picked


def classify_leakage(
    baseline: dict[str, float] | None,
    shifted: dict[str, float] | None,
    thresholds: LeakageThresholds15m = LEAKAGE,
) -> tuple[str, str]:
    """Return ``(verdict, rationale)`` for a paired baseline / shifted result.

    Escalating order — first matching rule wins. Same rules, same cut points, and
    the same ordering as the 4h ``classify_leakage``:

    1. Shifted arm produced nothing, or its expectancy fell to zero or below
       while the baseline was positive ⇒ ``LEAKAGE_CONFIRMED``. Under a one-bar
       delay a real edge thins; it does not vanish.
    2. Profit factor collapsed to breakeven from a healthy baseline, or lost more
       than ``pf_drop_confirm`` of its value ⇒ ``LEAKAGE_CONFIRMED``.
    3. Profit factor or win rate degraded materially while still profitable ⇒
       ``LEAKAGE_SUSPECT``.
    4. Otherwise ⇒ ``NO_CLEAR_LEAKAGE``.
    """
    if baseline is None:
        return (
            NO_CLEAR_LEAKAGE,
            "baseline produced no candidate — nothing to compare; run is inconclusive",
        )
    if shifted is None:
        return (
            LEAKAGE_CONFIRMED,
            "shifted run produced no surviving candidate while the baseline did: "
            "the entire candidate pool depended on same-bar feature information",
        )

    base_er = baseline["expectancy_r"]
    shift_er = shifted["expectancy_r"]
    if shift_er <= thresholds.expectancy_floor < base_er:
        return (
            LEAKAGE_CONFIRMED,
            f"OOS expectancy fell from {base_er:.4f}R to {shift_er:.4f}R "
            f"(<= {thresholds.expectancy_floor}) under a one-bar feature delay",
        )

    pf_base = baseline["profit_factor"]
    pf_shift = shifted["profit_factor"]
    pf_drop: float | None = None
    if math.isfinite(pf_base) and math.isfinite(pf_shift) and pf_base > 0:
        pf_drop = (pf_base - pf_shift) / pf_base

    if (
        math.isfinite(pf_shift)
        and pf_shift <= thresholds.pf_collapse_to
        and math.isfinite(pf_base)
        and pf_base >= thresholds.pf_baseline_floor
    ):
        return (
            LEAKAGE_CONFIRMED,
            f"profit factor collapsed {pf_base:.4f} → {pf_shift:.4f} "
            f"(<= {thresholds.pf_collapse_to}, i.e. no edge left) under a one-bar "
            f"feature delay",
        )

    if pf_drop is not None and pf_drop >= thresholds.pf_drop_confirm:
        return (
            LEAKAGE_CONFIRMED,
            f"profit factor lost {pf_drop * 100:.1f}% of its value "
            f"({pf_base:.4f} → {pf_shift:.4f}), beyond the "
            f"{thresholds.pf_drop_confirm * 100:.0f}% confirmation threshold",
        )

    wr_base = baseline["win_rate"]
    wr_shift = shifted["win_rate"]
    wr_drop = (wr_base - wr_shift) / wr_base if wr_base > 0 else None

    reasons: list[str] = []
    if pf_drop is not None and pf_drop >= thresholds.pf_drop_suspect:
        reasons.append(f"profit factor -{pf_drop * 100:.1f}% ({pf_base:.4f} → {pf_shift:.4f})")
    if wr_drop is not None and wr_drop >= thresholds.win_rate_drop_suspect:
        reasons.append(f"win rate -{wr_drop * 100:.1f}% ({wr_base:.4f} → {wr_shift:.4f})")
    if reasons:
        return (LEAKAGE_SUSPECT, "material but not total degradation: " + "; ".join(reasons))

    return (
        NO_CLEAR_LEAKAGE,
        f"metrics held up under a one-bar feature delay "
        f"(PF {pf_base:.4f} → {pf_shift:.4f}, win rate {wr_base:.4f} → {wr_shift:.4f})",
    )


@dataclass(frozen=True)
class FixedParamProbe15m:
    """Probe 1: one parameter set, evaluated with and without the delay."""

    params: dict[str, Any]
    baseline: dict[str, float] | None
    shifted: dict[str, float] | None
    deltas: list[MetricDelta15m]
    verdict: str
    rationale: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "params": self.params,
            "baseline": self.baseline,
            "shifted": self.shifted,
            "deltas": [delta.as_dict() for delta in self.deltas],
            "verdict": self.verdict,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class ReoptimizedProbe15m:
    """Probe 2: the whole search re-run with delayed features."""

    baseline: dict[str, float] | None
    shifted: dict[str, float] | None
    baseline_params: dict[str, Any] | None
    shifted_params: dict[str, Any] | None
    deltas: list[MetricDelta15m]
    verdict: str
    rationale: str
    params_changed: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "shifted": self.shifted,
            "baseline_params": self.baseline_params,
            "shifted_params": self.shifted_params,
            "deltas": [delta.as_dict() for delta in self.deltas],
            "verdict": self.verdict,
            "rationale": self.rationale,
            "params_changed": self.params_changed,
        }


@dataclass(frozen=True)
class ShiftValidation15m:
    """Both probes plus the combined verdict for one (symbol, architecture)."""

    symbol: str
    exit_mode: str
    fixed_probe: FixedParamProbe15m | None
    reoptimized_probe: ReoptimizedProbe15m | None
    verdict: str
    rationale: str
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "exit_mode": self.exit_mode,
            "fixed_probe": self.fixed_probe.as_dict() if self.fixed_probe else None,
            "reoptimized_probe": (
                self.reoptimized_probe.as_dict() if self.reoptimized_probe else None
            ),
            "verdict": self.verdict,
            "rationale": self.rationale,
            "notes": list(self.notes),
        }


_SEVERITY = {NO_CLEAR_LEAKAGE: 0, LEAKAGE_SUSPECT: 1, LEAKAGE_CONFIRMED: 2}


def combine_verdicts(
    fixed: FixedParamProbe15m | None,
    reoptimized: ReoptimizedProbe15m | None,
) -> tuple[str, str]:
    """Fold the two probes into one verdict.

    The fixed-parameter probe dominates because it is the one that holds
    parameters constant. The re-optimized probe can only ever *escalate* the
    verdict, never soften it: a clean re-optimization proves the pipeline can find
    something, not that the original configuration was honest.
    """
    if fixed is None and reoptimized is None:
        return NO_CLEAR_LEAKAGE, "no probe produced a result; run is inconclusive"
    if fixed is None:
        assert reoptimized is not None
        return (
            reoptimized.verdict,
            "fixed-parameter probe unavailable; falling back to the weaker "
            f"re-optimized probe: {reoptimized.rationale}",
        )

    verdict = fixed.verdict
    rationale = f"fixed-parameter probe (decisive): {fixed.rationale}"
    if reoptimized is not None and _SEVERITY[reoptimized.verdict] > _SEVERITY[verdict]:
        verdict = reoptimized.verdict
        rationale = (
            f"escalated by the re-optimized probe: {reoptimized.rationale} "
            f"(fixed-parameter probe said {fixed.verdict}: {fixed.rationale})"
        )
    elif reoptimized is not None:
        rationale += f"; re-optimized probe agreed or was milder ({reoptimized.verdict})"
    return verdict, rationale


def _deltas(
    baseline: dict[str, float] | None, shifted: dict[str, float] | None
) -> list[MetricDelta15m]:
    names = list(_PROBE_METRICS) + ["stability_frac", "wfo_efficiency"]
    return [
        _delta(
            name,
            baseline.get(name) if baseline else None,
            shifted.get(name) if shifted else None,
        )
        for name in names
    ]


def run_shift_validation_15m(
    df: pd.DataFrame,
    baseline_run: WfoRun15m,
    *,
    symbol: str = "",
    costs: CostModel15m = DEFAULT_COSTS,
    gate: GateThresholds15m = GATE,
    thresholds: LeakageThresholds15m = LEAKAGE,
    n_folds: int = DEFAULT_N_FOLDS,
    train_frac: float = DEFAULT_WF_SPLIT,
    stage_top: int = DEFAULT_STAGE_TOP,
    run_reoptimized: bool = True,
) -> ShiftValidation15m:
    """Run both probes against an already-completed baseline WFO run.

    ``baseline_run`` must be the unshifted (``feature_shift=0``) run whose winner
    is under test. Passing a shifted run would compare a delay against itself.
    """
    if baseline_run.feature_shift != NO_SHIFT:
        raise ValueError(
            f"baseline_run must be unshifted, got feature_shift="
            f"{baseline_run.feature_shift}"
        )

    notes: list[str] = []
    winner = baseline_run.best
    exit_mode = baseline_run.exit_mode

    fixed_probe: FixedParamProbe15m | None = None
    if winner is None:
        notes.append("baseline run produced no candidate; fixed-parameter probe skipped")
    else:
        baseline_fixed = _probe_metrics(
            evaluate_fixed_params(
                df,
                winner.params,
                symbol=symbol,
                costs=costs,
                gate=gate,
                n_folds=n_folds,
                train_frac=train_frac,
                feature_shift=NO_SHIFT,
            )
        )
        shifted_fixed = _probe_metrics(
            evaluate_fixed_params(
                df,
                winner.params,
                symbol=symbol,
                costs=costs,
                gate=gate,
                n_folds=n_folds,
                train_frac=train_frac,
                feature_shift=LEAKAGE_PROBE_SHIFT,
            )
        )
        verdict, rationale = classify_leakage(baseline_fixed, shifted_fixed, thresholds)
        fixed_probe = FixedParamProbe15m(
            params=winner.params.to_dict(),
            baseline=baseline_fixed,
            shifted=shifted_fixed,
            deltas=_deltas(baseline_fixed, shifted_fixed),
            verdict=verdict,
            rationale=rationale,
        )

    reoptimized_probe: ReoptimizedProbe15m | None = None
    if run_reoptimized:
        shifted_run = walk_forward_optimize_15m(
            df,
            exit_mode,
            symbol=symbol,
            costs=costs,
            gate=gate,
            n_folds=n_folds,
            train_frac=train_frac,
            stage_top=stage_top,
            feature_shift=LEAKAGE_PROBE_SHIFT,
            top=5,
        )
        baseline_re = _probe_metrics(winner)
        shifted_re = _probe_metrics(shifted_run.best)
        verdict, rationale = classify_leakage(baseline_re, shifted_re, thresholds)
        baseline_params = winner.params.to_dict() if winner else None
        shifted_params = (
            shifted_run.best.params.to_dict() if shifted_run.best is not None else None
        )
        reoptimized_probe = ReoptimizedProbe15m(
            baseline=baseline_re,
            shifted=shifted_re,
            baseline_params=baseline_params,
            shifted_params=shifted_params,
            deltas=_deltas(baseline_re, shifted_re),
            verdict=verdict,
            rationale=rationale,
            params_changed=baseline_params != shifted_params,
        )
    else:
        notes.append("re-optimized probe was not requested for this run")

    verdict, rationale = combine_verdicts(fixed_probe, reoptimized_probe)
    return ShiftValidation15m(
        symbol=symbol,
        exit_mode=exit_mode,
        fixed_probe=fixed_probe,
        reoptimized_probe=reoptimized_probe,
        verdict=verdict,
        rationale=rationale,
        notes=notes,
    )


__all__ = [
    "LEAKAGE_CONFIRMED",
    "LEAKAGE_SUSPECT",
    "NO_CLEAR_LEAKAGE",
    "FixedParamProbe15m",
    "MetricDelta15m",
    "ReoptimizedProbe15m",
    "ShiftValidation15m",
    "classify_leakage",
    "combine_verdicts",
    "run_shift_validation_15m",
]
