"""Paired-WFO leakage validation: identical optimization, features delayed by 1 bar.

Method
------
For each architecture under test the harness runs **two** independent probes on
the same bars. They answer different questions and both are reported.

**Probe 1 — fixed parameters (isolates leakage).** One validated parameter set is
evaluated across the OOS folds twice, at ``feature_shift=0`` and
``feature_shift=1``. Nothing is re-selected, so the delay is the *only* variable
and any metric change is attributable to feature timing alone. This is the direct
answer to "was the reported profit factor real?".

**Probe 2 — re-optimized (tests the methodology).** The full
``walk_forward_optimize`` is run twice, once per shift. Each arm is free to
select its own best parameters. This asks "can the pipeline still find an edge
when features are delayed?" — a weaker leakage test, because re-optimization can
find a *different* parameter set that works and thereby mask a leak in the
original one.

Running everything in one process on one frame is what makes the comparison
sound: fold geometry, grid, staging, ranking, fees, and slippage are bit-for-bit
identical, so any difference in the reported metrics is attributable to the one
bar of delay and nothing else.

The stored production artifact is *also* reported alongside the baseline re-run
as a reproducibility cross-check, but the paired baseline — not the artifact —
is the denominator for the change columns.

Interpretation
--------------
A genuine edge survives a one-bar delay with graceful degradation. An edge built
on information the bar could not have had collapses. ``classify_leakage``
encodes that in three verdicts; see ``LeakageThresholds`` for the cut points.
The fixed-parameter probe dominates the final assessment because it is the one
that holds parameters constant.

Known confound: ``wfo_efficiency > 1``
--------------------------------------
The production consolidation flags ``wfo_efficiency > 1`` (OOS expectancy above
in-sample expectancy) as ``LEAKAGE_SUSPECT``. That heuristic cannot separate
feature leakage from **selection-on-the-test-set**: ``walk_forward_optimize``
ranks its final pool by OOS expectancy (``_final_key``) and filters on OOS
robustness, so the reported OOS metric of the winning candidate is a maximum over
the shortlist and is optimistically biased by construction — with or without
leakage. If efficiency stays above 1 (or rises) after the shift, selection bias,
not look-ahead, is the better explanation. ``selection_spread`` quantifies it by
reporting the OOS expectancy distribution across the whole shortlist.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import pandas as pd

from engine.backtest.metrics import (
    annualized_sharpe_ratio,
    max_drawdown_pct,
    profit_factor_from_pnls,
)
from engine.backtest.metrics import expectancy_r as mean_expectancy_r
from engine.feature_shift import LEAKAGE_PROBE_SHIFT, NO_SHIFT
from engine.optimize import (
    ARCHITECTURE_ARM_LETTER,
    ARCHITECTURE_LABELS,
    DEFAULT_N_FOLDS,
    DEFAULT_STAGE_TOP,
    DEFAULT_WF_SPLIT,
    DONCHIAN_ATR_WFO_GRID,
    AnyParamSet,
    WfoCandidate,
    iter_anchored_windows,
    run_atr_backtest,
    walk_forward_optimize,
)

LEAKAGE_CONFIRMED = "LEAKAGE_CONFIRMED"
LEAKAGE_SUSPECT = "LEAKAGE_SUSPECT"
NO_CLEAR_LEAKAGE = "NO_CLEAR_LEAKAGE"

#: Architectures that use the regime filter, keyed by ``ARCHITECTURE_LABELS`` key.
_ARCH_SPEC: dict[str, tuple[bool, str]] = {
    "baseline_no_regime_fixed_rr": (False, "fixed_rr"),
    "regime_fixed_rr": (True, "fixed_rr"),
    "regime_chandelier": (True, "chandelier"),
    "regime_partial_tp": (True, "partial_tp"),
}


@dataclass(frozen=True)
class LeakageThresholds:
    """Cut points for the leakage verdict.

    ``pf_collapse_to`` is the level at which a profit factor stops describing a
    tradable edge: at 1.0 gross wins equal gross losses. A shifted PF at or
    below this while the baseline was comfortably above it is the signature the
    user asked to treat as proof rather than warning.
    """

    #: Shifted PF at/below this ⇒ the edge is gone.
    pf_collapse_to: float = 1.05
    #: Baseline PF must exceed this for a collapse to be meaningful.
    pf_baseline_floor: float = 1.30
    #: Relative PF loss (fraction) that alone constitutes confirmation.
    pf_drop_confirm: float = 0.50
    #: Relative PF loss (fraction) that raises suspicion.
    pf_drop_suspect: float = 0.20
    #: Relative win-rate loss (fraction) that raises suspicion.
    win_rate_drop_suspect: float = 0.15
    #: Shifted expectancy at/below this ⇒ the edge is gone.
    expectancy_floor: float = 0.0


DEFAULT_THRESHOLDS = LeakageThresholds()


@dataclass(frozen=True)
class ShiftMetrics:
    """Out-of-sample metric bundle for one WFO arm.

    ``profit_factor`` / ``win_rate`` / ``expectancy_r`` / ``max_drawdown_pct`` /
    ``n_trades`` are the aggregated OOS figures the WFO itself reports.
    ``total_return_pct`` and ``sharpe_ratio`` are recomputed here from the
    chained OOS equity curve because ``WindowMetrics`` does not carry them.
    """

    feature_shift: int
    n_trades: int
    win_rate: float
    profit_factor: float
    expectancy_r: float
    max_drawdown_pct: float
    total_return_pct: float
    sharpe_ratio: float
    wfo_efficiency: float
    stability_frac: float
    is_expectancy_r: float
    is_n_trades: int
    is_profit_factor: float
    flag: str
    params: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetricDelta:
    """Original → shifted change for one metric."""

    metric: str
    original: float | None
    shifted: float | None
    absolute: float | None
    percent: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FixedParamProbe:
    """Probe 1: one parameter set, evaluated with and without the delay.

    This is the probe that isolates leakage, because ``params`` is identical on
    both sides — no re-selection can rescue a leaky configuration.
    """

    params: dict[str, Any]
    params_source: str
    baseline: dict[str, float]
    shifted: dict[str, float]
    deltas: list[MetricDelta]
    verdict: str
    rationale: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "params": self.params,
            "params_source": self.params_source,
            "baseline": self.baseline,
            "shifted": self.shifted,
            "deltas": [d.as_dict() for d in self.deltas],
            "verdict": self.verdict,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class SelectionSpread:
    """OOS expectancy distribution across the shortlist that produced the winner.

    Quantifies selection-on-the-test-set: when the winner's OOS expectancy sits
    far above the shortlist median, the reported figure is a maximum over many
    trials rather than an unbiased estimate.
    """

    n_candidates: int
    best_oos_expectancy_r: float
    median_oos_expectancy_r: float
    worst_oos_expectancy_r: float
    best_minus_median: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArchitectureShiftResult:
    """Paired baseline / shifted outcome plus verdict for one architecture."""

    architecture: str
    arm: str
    label: str
    symbol: str
    timeframe: str
    bars: int
    baseline: ShiftMetrics | None
    shifted: ShiftMetrics | None
    deltas: list[MetricDelta]
    verdict: str
    rationale: str
    stored_artifact: dict[str, Any] | None = None
    fixed_probe: FixedParamProbe | None = None
    reoptimized_verdict: str = ""
    reoptimized_rationale: str = ""
    selection_spread: SelectionSpread | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "arm": self.arm,
            "label": self.label,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bars": self.bars,
            "baseline": self.baseline.as_dict() if self.baseline else None,
            "shifted": self.shifted.as_dict() if self.shifted else None,
            "deltas": [d.as_dict() for d in self.deltas],
            "verdict": self.verdict,
            "rationale": self.rationale,
            "stored_artifact": self.stored_artifact,
            "fixed_param_probe": (
                self.fixed_probe.as_dict() if self.fixed_probe else None
            ),
            "reoptimized_probe": {
                "verdict": self.reoptimized_verdict,
                "rationale": self.reoptimized_rationale,
            },
            "selection_spread": (
                self.selection_spread.as_dict() if self.selection_spread else None
            ),
        }


# ---------------------------------------------------------------------------
# Metric recomputation
# ---------------------------------------------------------------------------


def _finite(value: float) -> float:
    return float(value) if math.isfinite(value) else float("nan")


def oos_metric_bundle(
    df: pd.DataFrame,
    params: AnyParamSet,
    *,
    use_regime_filter: bool,
    feature_shift: int,
    wf_split: float = DEFAULT_WF_SPLIT,
    n_folds: int = DEFAULT_N_FOLDS,
    initial_balance: float = 10_000.0,
    fee_pct: float = 0.00075,
    slippage_pct: float = 0.0005,
    risk_per_trade_pct: float = 1.0,
) -> dict[str, float]:
    """Re-run one parameter set across every OOS fold and aggregate.

    Chains fold equity curves the same way ``walk_forward_optimize`` does, then
    adds ``total_return_pct`` and an annualized ``sharpe_ratio`` derived from
    the chained curve's bar-to-bar returns.
    """
    windows = iter_anchored_windows(len(df), n_folds=n_folds, train_frac=wf_split)
    r_multiples: list[float] = []
    pnls: list[float] = []
    equity: list[float] = [initial_balance]
    stamps: list[pd.Timestamp] = []
    fold_mdds: list[float] = []

    for w in windows:
        df_test = df.iloc[w.test_start : w.test_end].reset_index(drop=True)
        result = run_atr_backtest(
            df_test,
            params,
            strategy="donchian_atr",
            use_regime_filter=use_regime_filter,
            initial_balance=initial_balance,
            fee_pct=fee_pct,
            slippage_pct=slippage_pct,
            risk_per_trade_pct=risk_per_trade_pct,
            feature_shift=feature_shift,
        )
        fold_mdds.append(float(result.max_drawdown_pct))
        for tr in result.trade_records:
            r_multiples.append(float(tr.r_multiple))
            pnls.append(float(tr.pnl))
        if result.equity_curve:
            start_eq = equity[-1]
            base = result.equity_curve[0] or initial_balance
            scale = start_eq / base if base else 1.0
            ts = pd.to_datetime(df_test["timestamp"], utc=True)
            for offset, eq in enumerate(result.equity_curve[1:], start=1):
                equity.append(float(eq) * scale)
                stamps.append(pd.Timestamp(ts.iloc[offset]))

    n = len(r_multiples)
    wins = sum(1 for r in r_multiples if r > 0.0)
    agg_mdd = _finite(max_drawdown_pct(equity)) if len(equity) > 1 else 0.0
    if fold_mdds:
        agg_mdd = max(agg_mdd, max(fold_mdds))

    total_return_pct = 0.0
    if len(equity) > 1 and equity[0]:
        total_return_pct = (equity[-1] / equity[0] - 1.0) * 100.0

    # ``equity`` is [initial] + one point per non-first OOS bar, so
    # pct_change().dropna() lines up 1:1 with ``stamps``.
    sharpe = float("nan")
    returns = pd.Series(equity, dtype=float).pct_change().dropna()
    if len(returns) == len(stamps) and len(stamps) >= 2:
        sharpe = _finite(annualized_sharpe_ratio(returns, stamps))

    return {
        "n_trades": float(n),
        "win_rate": (wins / n) if n else 0.0,
        "expectancy_r": float(mean_expectancy_r(r_multiples)) if n else 0.0,
        "profit_factor": _finite(profit_factor_from_pnls(pnls)) if n else 0.0,
        "max_drawdown_pct": agg_mdd,
        "total_return_pct": total_return_pct,
        "sharpe_ratio": sharpe,
    }


def _params_dict(params: AnyParamSet) -> dict[str, Any]:
    return {k: v for k, v in asdict(params).items()}  # type: ignore[call-overload]


def _metrics_from_candidate(
    df: pd.DataFrame,
    candidate: WfoCandidate,
    *,
    use_regime_filter: bool,
    feature_shift: int,
    wf_split: float,
    n_folds: int,
    initial_balance: float,
    fee_pct: float,
    slippage_pct: float,
    risk_per_trade_pct: float,
) -> ShiftMetrics:
    extended = oos_metric_bundle(
        df,
        candidate.params,
        use_regime_filter=use_regime_filter,
        feature_shift=feature_shift,
        wf_split=wf_split,
        n_folds=n_folds,
        initial_balance=initial_balance,
        fee_pct=fee_pct,
        slippage_pct=slippage_pct,
        risk_per_trade_pct=risk_per_trade_pct,
    )
    test = candidate.test
    return ShiftMetrics(
        feature_shift=feature_shift,
        n_trades=int(test.n_trades) if test else 0,
        win_rate=float(test.win_rate) if test else 0.0,
        profit_factor=_finite(test.profit_factor) if test else float("nan"),
        expectancy_r=float(test.expectancy_r) if test else 0.0,
        max_drawdown_pct=float(test.max_drawdown_pct) if test else 0.0,
        total_return_pct=extended["total_return_pct"],
        sharpe_ratio=extended["sharpe_ratio"],
        wfo_efficiency=_finite(candidate.wfo_efficiency),
        stability_frac=float(candidate.stability_frac),
        is_expectancy_r=float(candidate.train.expectancy_r),
        is_n_trades=int(candidate.train.n_trades),
        is_profit_factor=_finite(candidate.train.profit_factor),
        flag=str(candidate.flag),
        params=_params_dict(candidate.params),
    )


# ---------------------------------------------------------------------------
# Deltas + verdict
# ---------------------------------------------------------------------------

#: Metrics reported in the before/after table, in display order.
REPORT_METRICS: tuple[str, ...] = (
    "profit_factor",
    "win_rate",
    "total_return_pct",
    "max_drawdown_pct",
    "n_trades",
    "sharpe_ratio",
    "expectancy_r",
    "wfo_efficiency",
    "stability_frac",
    "is_profit_factor",
    "is_expectancy_r",
)


def metric_deltas(
    baseline: ShiftMetrics | None,
    shifted: ShiftMetrics | None,
    metrics: Sequence[str] = REPORT_METRICS,
) -> list[MetricDelta]:
    """Absolute and percentage change for each reported metric."""
    out: list[MetricDelta] = []
    for name in metrics:
        orig = getattr(baseline, name, None) if baseline is not None else None
        shift = getattr(shifted, name, None) if shifted is not None else None
        orig_f = float(orig) if isinstance(orig, (int, float)) else None
        shift_f = float(shift) if isinstance(shift, (int, float)) else None
        absolute: float | None = None
        percent: float | None = None
        if orig_f is not None and shift_f is not None:
            if math.isfinite(orig_f) and math.isfinite(shift_f):
                absolute = shift_f - orig_f
                if orig_f != 0.0:
                    percent = (absolute / abs(orig_f)) * 100.0
        out.append(
            MetricDelta(
                metric=name,
                original=orig_f,
                shifted=shift_f,
                absolute=absolute,
                percent=percent,
            )
        )
    return out


def classify_leakage(
    baseline: ShiftMetrics | None,
    shifted: ShiftMetrics | None,
    thresholds: LeakageThresholds = DEFAULT_THRESHOLDS,
) -> tuple[str, str]:
    """Return ``(verdict, rationale)`` for a paired baseline / shifted result.

    Escalating order — the first matching rule wins:

    1. The shifted arm produced no robust candidate at all, or its expectancy
       fell to zero/negative ⇒ ``LEAKAGE_CONFIRMED``. Under a one-bar delay a
       real edge thins; it does not vanish.
    2. Profit factor collapsed to ~breakeven from a healthy baseline, or lost
       more than ``pf_drop_confirm`` of its value ⇒ ``LEAKAGE_CONFIRMED``.
    3. Profit factor or win rate degraded materially but the arm is still
       profitable ⇒ ``LEAKAGE_SUSPECT``.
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

    if shifted.expectancy_r <= thresholds.expectancy_floor < baseline.expectancy_r:
        return (
            LEAKAGE_CONFIRMED,
            f"OOS expectancy fell from {baseline.expectancy_r:.4f}R to "
            f"{shifted.expectancy_r:.4f}R (<= {thresholds.expectancy_floor}) "
            f"under a one-bar feature delay",
        )

    pf_base = baseline.profit_factor
    pf_shift = shifted.profit_factor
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
            f"(<= {thresholds.pf_collapse_to}, i.e. no edge left) under a "
            f"one-bar feature delay",
        )

    if pf_drop is not None and pf_drop >= thresholds.pf_drop_confirm:
        return (
            LEAKAGE_CONFIRMED,
            f"profit factor lost {pf_drop * 100:.1f}% of its value "
            f"({pf_base:.4f} → {pf_shift:.4f}), beyond the "
            f"{thresholds.pf_drop_confirm * 100:.0f}% confirmation threshold",
        )

    wr_drop: float | None = None
    if baseline.win_rate > 0:
        wr_drop = (baseline.win_rate - shifted.win_rate) / baseline.win_rate

    reasons: list[str] = []
    if pf_drop is not None and pf_drop >= thresholds.pf_drop_suspect:
        reasons.append(
            f"profit factor -{pf_drop * 100:.1f}% ({pf_base:.4f} → {pf_shift:.4f})"
        )
    if wr_drop is not None and wr_drop >= thresholds.win_rate_drop_suspect:
        reasons.append(
            f"win rate -{wr_drop * 100:.1f}% "
            f"({baseline.win_rate:.4f} → {shifted.win_rate:.4f})"
        )
    if reasons:
        return (
            LEAKAGE_SUSPECT,
            "material but not total degradation: " + "; ".join(reasons),
        )

    return (
        NO_CLEAR_LEAKAGE,
        f"metrics held up under a one-bar feature delay "
        f"(PF {pf_base:.4f} → {pf_shift:.4f}, "
        f"win rate {baseline.win_rate:.4f} → {shifted.win_rate:.4f})",
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _best_candidate(candidates: Sequence[WfoCandidate]) -> WfoCandidate | None:
    """Top-ranked candidate — ``walk_forward_optimize`` already sorted the pool."""
    return candidates[0] if candidates else None


#: Metrics the fixed-parameter probe compares (all recomputed from OOS folds).
FIXED_PROBE_METRICS: tuple[str, ...] = (
    "profit_factor",
    "win_rate",
    "total_return_pct",
    "max_drawdown_pct",
    "n_trades",
    "sharpe_ratio",
    "expectancy_r",
)


def _bundle_to_metrics(bundle: Mapping[str, float], feature_shift: int) -> ShiftMetrics:
    """Wrap a metric bundle so ``classify_leakage`` can score it.

    WFO-level fields (efficiency, stability, IS metrics) are not defined for a
    fixed-parameter evaluation — no optimization happened — so they are NaN and
    play no part in the verdict.
    """
    return ShiftMetrics(
        feature_shift=feature_shift,
        n_trades=int(bundle.get("n_trades", 0)),
        win_rate=float(bundle.get("win_rate", 0.0)),
        profit_factor=float(bundle.get("profit_factor", float("nan"))),
        expectancy_r=float(bundle.get("expectancy_r", 0.0)),
        max_drawdown_pct=float(bundle.get("max_drawdown_pct", 0.0)),
        total_return_pct=float(bundle.get("total_return_pct", 0.0)),
        sharpe_ratio=float(bundle.get("sharpe_ratio", float("nan"))),
        wfo_efficiency=float("nan"),
        stability_frac=float("nan"),
        is_expectancy_r=float("nan"),
        is_n_trades=0,
        is_profit_factor=float("nan"),
        flag="FIXED_PARAMS",
    )


def run_fixed_param_probe(
    df: pd.DataFrame,
    params: AnyParamSet,
    *,
    params_source: str,
    use_regime_filter: bool,
    probe_shift: int = LEAKAGE_PROBE_SHIFT,
    wf_split: float = DEFAULT_WF_SPLIT,
    n_folds: int = DEFAULT_N_FOLDS,
    initial_balance: float = 10_000.0,
    fee_pct: float = 0.00075,
    slippage_pct: float = 0.0005,
    risk_per_trade_pct: float = 1.0,
    thresholds: LeakageThresholds = DEFAULT_THRESHOLDS,
) -> FixedParamProbe:
    """Evaluate ONE parameter set with and without the feature delay.

    The decisive leakage test: identical parameters, identical folds, identical
    costs — only the one-bar delay differs.
    """
    common = dict(
        use_regime_filter=use_regime_filter,
        wf_split=wf_split,
        n_folds=n_folds,
        initial_balance=initial_balance,
        fee_pct=fee_pct,
        slippage_pct=slippage_pct,
        risk_per_trade_pct=risk_per_trade_pct,
    )
    base_bundle = oos_metric_bundle(df, params, feature_shift=NO_SHIFT, **common)
    shift_bundle = oos_metric_bundle(df, params, feature_shift=probe_shift, **common)

    base_metrics = _bundle_to_metrics(base_bundle, NO_SHIFT)
    shift_metrics = _bundle_to_metrics(shift_bundle, probe_shift)
    verdict, rationale = classify_leakage(base_metrics, shift_metrics, thresholds)

    return FixedParamProbe(
        params=_params_dict(params),
        params_source=params_source,
        baseline=dict(base_bundle),
        shifted=dict(shift_bundle),
        deltas=metric_deltas(base_metrics, shift_metrics, FIXED_PROBE_METRICS),
        verdict=verdict,
        rationale=rationale,
    )


def _selection_spread(candidates: Sequence[WfoCandidate]) -> SelectionSpread | None:
    """Summarize how much the winner's OOS metric owes to being the maximum."""
    ers = [
        float(c.test.expectancy_r)
        for c in candidates
        if c.test is not None and math.isfinite(c.test.expectancy_r)
    ]
    if not ers:
        return None
    ers_sorted = sorted(ers, reverse=True)
    best = ers_sorted[0]
    median = float(pd.Series(ers_sorted).median())
    return SelectionSpread(
        n_candidates=len(ers_sorted),
        best_oos_expectancy_r=best,
        median_oos_expectancy_r=median,
        worst_oos_expectancy_r=ers_sorted[-1],
        best_minus_median=best - median,
    )


#: Verdict severity for combining the two probes.
_VERDICT_RANK: dict[str, int] = {
    NO_CLEAR_LEAKAGE: 0,
    LEAKAGE_SUSPECT: 1,
    LEAKAGE_CONFIRMED: 2,
}


def combine_verdicts(
    fixed: tuple[str, str] | None,
    reoptimized: tuple[str, str],
) -> tuple[str, str]:
    """Fold the two probes into one assessment.

    The fixed-parameter probe is authoritative for leakage because it holds
    parameters constant. The re-optimized probe can only *escalate* the verdict:
    if the pipeline cannot rediscover an edge under delayed features, that is
    additional evidence even when the fixed set survived.
    """
    if fixed is None:
        verdict, rationale = reoptimized
        return verdict, f"re-optimized probe only — {rationale}"
    fixed_verdict, fixed_rationale = fixed
    reopt_verdict, reopt_rationale = reoptimized
    if _VERDICT_RANK[reopt_verdict] > _VERDICT_RANK[fixed_verdict]:
        return (
            reopt_verdict,
            f"re-optimized probe is the more severe signal — {reopt_rationale} "
            f"(fixed-parameter probe: {fixed_verdict} — {fixed_rationale})",
        )
    return (
        fixed_verdict,
        f"fixed-parameter probe (decisive) — {fixed_rationale} "
        f"(re-optimized probe: {reopt_verdict} — {reopt_rationale})",
    )


def run_shift_validation(
    df: pd.DataFrame,
    architectures: Sequence[str],
    *,
    symbol: str,
    timeframe: str,
    wf_split: float = DEFAULT_WF_SPLIT,
    n_folds: int = DEFAULT_N_FOLDS,
    top: int = 10,
    stage_top: int = DEFAULT_STAGE_TOP,
    n_jobs: int = 1,
    initial_balance: float = 10_000.0,
    fee_pct: float = 0.00075,
    slippage_pct: float = 0.0005,
    risk_per_trade_pct: float = 1.0,
    probe_shift: int = LEAKAGE_PROBE_SHIFT,
    thresholds: LeakageThresholds = DEFAULT_THRESHOLDS,
    stored_artifacts: Mapping[str, dict[str, Any]] | None = None,
    fixed_params: Mapping[str, AnyParamSet] | None = None,
    grid_overrides: Mapping[str, Sequence[Any]] | None = None,
    log: Any = print,
) -> list[ArchitectureShiftResult]:
    """Run both probes for each architecture.

    ``fixed_params`` supplies the originally validated parameter set per
    architecture for probe 1. When an architecture is absent from it, the
    baseline re-run's winner is used instead and labelled as such — nothing is
    invented, and the report states which source was used.

    Every keyword other than ``probe_shift`` is applied identically to both
    arms — that identity is the whole experiment.
    """
    results: list[ArchitectureShiftResult] = []

    for arch_key in architectures:
        if arch_key not in _ARCH_SPEC:
            raise ValueError(
                f"unknown architecture {arch_key!r}; "
                f"expected any of {sorted(_ARCH_SPEC)}"
            )
        use_regime, exit_mode = _ARCH_SPEC[arch_key]
        grid = dict(DONCHIAN_ATR_WFO_GRID)
        grid["exit_mode"] = [exit_mode]
        if grid_overrides:
            grid.update({k: list(v) for k, v in grid_overrides.items()})

        arm_metrics: dict[int, ShiftMetrics | None] = {}
        arm_candidates: dict[int, Sequence[WfoCandidate]] = {}
        arm_params: dict[int, AnyParamSet | None] = {}
        for shift in (NO_SHIFT, probe_shift):
            log(
                f"\n######## {ARCHITECTURE_LABELS[arch_key]} "
                f"— feature_shift={shift} ########"
            )
            candidates = walk_forward_optimize(
                df,
                strategy="donchian_atr",
                wf_split=wf_split,
                n_folds=n_folds,
                top=top,
                grid=grid,
                n_jobs=n_jobs,
                stage_top=stage_top,
                use_regime_filter=use_regime,
                apply_robustness_filter=True,
                initial_balance=initial_balance,
                fee_pct=fee_pct,
                slippage_pct=slippage_pct,
                risk_per_trade_pct=risk_per_trade_pct,
                feature_shift=shift,
            )
            arm_candidates[shift] = candidates
            best = _best_candidate(candidates)
            arm_params[shift] = best.params if best is not None else None
            if best is None:
                log(f"  no candidate survived (feature_shift={shift})")
                arm_metrics[shift] = None
                continue
            arm_metrics[shift] = _metrics_from_candidate(
                df,
                best,
                use_regime_filter=use_regime,
                feature_shift=shift,
                wf_split=wf_split,
                n_folds=n_folds,
                initial_balance=initial_balance,
                fee_pct=fee_pct,
                slippage_pct=slippage_pct,
                risk_per_trade_pct=risk_per_trade_pct,
            )

        baseline = arm_metrics.get(NO_SHIFT)
        shifted = arm_metrics.get(probe_shift)
        reopt_verdict, reopt_rationale = classify_leakage(baseline, shifted, thresholds)

        # ---- Probe 1: fixed parameters (decisive) -------------------------
        fixed_probe: FixedParamProbe | None = None
        probe_params = (fixed_params or {}).get(arch_key)
        params_source = "validated WFO artifact"
        if probe_params is None:
            probe_params = arm_params.get(NO_SHIFT)
            params_source = "baseline re-run best candidate (no artifact params)"
        if probe_params is not None:
            log(
                f"\n-------- {ARCHITECTURE_LABELS[arch_key]} "
                f"— fixed-parameter probe ({params_source}) --------"
            )
            fixed_probe = run_fixed_param_probe(
                df,
                probe_params,
                params_source=params_source,
                use_regime_filter=use_regime,
                probe_shift=probe_shift,
                wf_split=wf_split,
                n_folds=n_folds,
                initial_balance=initial_balance,
                fee_pct=fee_pct,
                slippage_pct=slippage_pct,
                risk_per_trade_pct=risk_per_trade_pct,
                thresholds=thresholds,
            )
            log(
                f"  fixed-param PF {fixed_probe.baseline['profit_factor']:.4f} → "
                f"{fixed_probe.shifted['profit_factor']:.4f} "
                f"⇒ {fixed_probe.verdict}"
            )

        verdict, rationale = combine_verdicts(
            (fixed_probe.verdict, fixed_probe.rationale) if fixed_probe else None,
            (reopt_verdict, reopt_rationale),
        )
        results.append(
            ArchitectureShiftResult(
                architecture=arch_key,
                arm=ARCHITECTURE_ARM_LETTER[arch_key],
                label=ARCHITECTURE_LABELS[arch_key],
                symbol=symbol,
                timeframe=timeframe,
                bars=len(df),
                baseline=baseline,
                shifted=shifted,
                deltas=metric_deltas(baseline, shifted),
                verdict=verdict,
                rationale=rationale,
                stored_artifact=(stored_artifacts or {}).get(arch_key),
                fixed_probe=fixed_probe,
                reoptimized_verdict=reopt_verdict,
                reoptimized_rationale=reopt_rationale,
                selection_spread=_selection_spread(arm_candidates.get(NO_SHIFT, [])),
            )
        )
        log(f"  verdict[{arch_key}] = {verdict} — {rationale}")

    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

_METRIC_LABELS: dict[str, str] = {
    "profit_factor": "Profit Factor (OOS)",
    "win_rate": "Win Rate (OOS)",
    "total_return_pct": "Total Return %",
    "max_drawdown_pct": "Max Drawdown %",
    "n_trades": "Trade Count (OOS)",
    "sharpe_ratio": "Sharpe Ratio",
    "expectancy_r": "Expectancy R (OOS)",
    "wfo_efficiency": "WFO Efficiency",
    "stability_frac": "Stability Frac",
    "is_profit_factor": "Profit Factor (IS)",
    "is_expectancy_r": "Expectancy R (IS)",
}


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and not math.isfinite(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.4f}"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    if not math.isfinite(value):
        return "n/a"
    return f"{value:+.1f}%"


def format_shift_report(
    results: Sequence[ArchitectureShiftResult],
    *,
    probe_shift: int = LEAKAGE_PROBE_SHIFT,
) -> str:
    """Markdown before/after report with the final leakage assessment."""
    lines: list[str] = [
        "# Shift-Validation Report — Look-Ahead / Feature-Leakage Probe",
        "",
        f"Every derived model input delayed by **{probe_shift} candle** "
        "(ATR, ADX, Donchian bands, EMA-200 direction, ATR volatility "
        "percentile, and the regime mask derived from them). Raw OHLCV is not "
        "shifted — price is the observation, not a feature.",
        "",
        "Two probes per architecture:",
        "",
        "1. **Fixed parameters (decisive).** One validated parameter set "
        "evaluated across the OOS folds at `feature_shift=0` and "
        f"`feature_shift={probe_shift}`. Nothing is re-selected, so the delay is "
        "the only variable and any change is attributable to feature timing.",
        "2. **Re-optimized (methodology check).** Full `walk_forward_optimize` "
        "run per shift, each arm free to select its own parameters. Weaker as a "
        "leakage test — re-optimization can find a different set that works and "
        "mask a leak in the original one.",
        "",
        "In the re-optimized table `Original` is the paired baseline re-run "
        "(`feature_shift=0`) on identical bars, grid, folds, and costs. The "
        "stored production artifact is shown separately as a reproducibility "
        "cross-check.",
        "",
    ]

    for res in results:
        lines.append(f"## Arm {res.arm} — {res.label}")
        lines.append("")
        lines.append(
            f"Symbol `{res.symbol}` · timeframe `{res.timeframe}` · "
            f"{res.bars} bars"
        )
        lines.append("")

        if res.fixed_probe is not None:
            probe = res.fixed_probe
            lines.append("### Probe 1 — fixed parameters (decisive)")
            lines.append("")
            lines.append(f"Parameter source: {probe.params_source}")
            lines.append("")
            lines.append(f"`{probe.params}`")
            lines.append("")
            lines.append(
                f"| {'Metric':<22} | {'Original':>12} | {'Shifted':>12} | "
                f"{'Abs Δ':>12} | {'% Δ':>9} |"
            )
            lines.append(
                f"|{'-' * 24}|{'-' * 14}|{'-' * 14}|{'-' * 14}|{'-' * 11}|"
            )
            for delta in probe.deltas:
                label = _METRIC_LABELS.get(delta.metric, delta.metric)
                lines.append(
                    f"| {label:<22} | {_fmt(delta.original):>12} | "
                    f"{_fmt(delta.shifted):>12} | {_fmt(delta.absolute):>12} | "
                    f"{_fmt_pct(delta.percent):>9} |"
                )
            lines.append("")
            lines.append(f"Probe 1 verdict: `{probe.verdict}` — {probe.rationale}")
            lines.append("")

        lines.append("### Probe 2 — re-optimized per arm (methodology check)")
        lines.append("")
        header = (
            f"| {'Metric':<22} | {'Original':>12} | {'Shifted':>12} | "
            f"{'Abs Δ':>12} | {'% Δ':>9} |"
        )
        lines.append(header)
        lines.append(f"|{'-' * 24}|{'-' * 14}|{'-' * 14}|{'-' * 14}|{'-' * 11}|")
        for delta in res.deltas:
            label = _METRIC_LABELS.get(delta.metric, delta.metric)
            lines.append(
                f"| {label:<22} | {_fmt(delta.original):>12} | "
                f"{_fmt(delta.shifted):>12} | {_fmt(delta.absolute):>12} | "
                f"{_fmt_pct(delta.percent):>9} |"
            )
        lines.append("")
        if res.baseline is not None:
            lines.append(f"Baseline params: `{res.baseline.params}`")
        if res.shifted is not None:
            lines.append(f"Shifted params: `{res.shifted.params}`")
        lines.append("")
        if res.reoptimized_verdict:
            lines.append(
                f"Probe 2 verdict: `{res.reoptimized_verdict}` — "
                f"{res.reoptimized_rationale}"
            )
            lines.append("")

        if res.selection_spread is not None:
            spread = res.selection_spread
            lines.append("### Selection-on-the-test-set diagnostic")
            lines.append("")
            lines.append(
                f"The winning candidate's OOS expectancy is the maximum over "
                f"{spread.n_candidates} shortlisted candidates, all of which "
                f"were ranked *by that same OOS metric*:"
            )
            lines.append("")
            lines.append(
                f"- best `{spread.best_oos_expectancy_r:.4f}` R · median "
                f"`{spread.median_oos_expectancy_r:.4f}` R · worst "
                f"`{spread.worst_oos_expectancy_r:.4f}` R"
            )
            lines.append(
                f"- best − median = `{spread.best_minus_median:.4f}` R — the "
                f"optimistic bias the reported OOS figure carries independently "
                f"of any feature leakage"
            )
            lines.append("")

        if res.stored_artifact:
            art = res.stored_artifact
            lines.append("### Stored production artifact (cross-check)")
            lines.append("")
            for key in (
                "profit_factor",
                "win_rate",
                "expectancy_r",
                "max_drawdown_pct",
                "total_trades",
                "wfo_efficiency",
                "leakage_flag",
                "source",
            ):
                if key in art and art[key] is not None:
                    lines.append(f"- `{key}` = `{art[key]}`")
            lines.append("")

        lines.append(f"**Final verdict: `{res.verdict}`** — {res.rationale}")
        lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append(
        f"| {'Arm':<4} | {'Architecture':<40} | {'Probe 1 (fixed)':<18} | "
        f"{'Probe 2 (re-opt)':<18} | {'Final':<18} |"
    )
    lines.append(
        f"|{'-' * 6}|{'-' * 42}|{'-' * 20}|{'-' * 20}|{'-' * 20}|"
    )
    for res in results:
        fixed = res.fixed_probe.verdict if res.fixed_probe else "n/a"
        lines.append(
            f"| {res.arm:<4} | {res.label:<40} | {fixed:<18} | "
            f"{res.reoptimized_verdict or 'n/a':<18} | {res.verdict:<18} |"
        )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_THRESHOLDS",
    "FIXED_PROBE_METRICS",
    "LEAKAGE_CONFIRMED",
    "LEAKAGE_SUSPECT",
    "NO_CLEAR_LEAKAGE",
    "REPORT_METRICS",
    "ArchitectureShiftResult",
    "FixedParamProbe",
    "LeakageThresholds",
    "MetricDelta",
    "SelectionSpread",
    "ShiftMetrics",
    "classify_leakage",
    "combine_verdicts",
    "format_shift_report",
    "metric_deltas",
    "oos_metric_bundle",
    "run_fixed_param_probe",
    "run_shift_validation",
]
