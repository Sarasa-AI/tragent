"""Walk-forward optimization for the 15m architecture.

Geometry
--------
Anchored expanding folds, identical in construction to the 4h track: the first
``train_frac`` of bars is train-only, the remainder is cut into ``n_folds``
contiguous OOS segments, and fold ``k`` trains on everything before its own test
segment. Copying the geometry is deliberate — the two tracks should differ in
their *strategies*, not in how honestly they are measured.

Two-stage screen
----------------
Stage 1 scores the whole grid on fold 0's training slice and keeps the top
``stage_top``. Stage 2 evaluates only those across every fold, in and out of
sample. Same shape as the 4h screen.

Where this deliberately differs from the 4h implementation
----------------------------------------------------------
Features are computed **once over the whole frame and then sliced per fold**,
instead of being recomputed inside each fold's slice. At 4h, with ~18k bars and
a ~200-bar warm-up, per-slice recomputation costs about 1% of a test fold. At
15m the longest lookback is 2,880 bars (a 30-day volatility rank) and a test fold
is ~11k bars, so per-slice recomputation would throw away roughly a quarter of
every OOS fold and bias the results toward whatever the strategy does in its
first month.

This is safe *only* because every feature in ``architectures_15m.features`` is a
trailing-only function of bars at or before its own index, so the value at index
``i`` is identical whether it was computed on ``df`` or on ``df[:i+1]``.
``tests/test_15m_causality.py`` proves that by truncation for every feature and
every grid lookback. If a non-trailing feature is ever added, this slicing
becomes look-ahead and that test is what will catch it.

Selection bias
--------------
Final ranking is by OOS expectancy, matching the 4h ``_final_key``. That makes
the winner's OOS metric a maximum over the shortlist and therefore optimistically
biased *by construction*, independent of any leakage. ``SelectionSpread`` records
the shortlist's OOS expectancy distribution so the size of that bias is visible
in the report rather than implicit. This is the same confound documented in
``engine/validation/leakage.py``; it is not fixed here, it is measured.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from architectures_15m.backtest import (
    DEFAULT_INITIAL_EQUITY,
    DEFAULT_RISK_PER_TRADE_FRAC,
    TradeBuffers,
    TradeLedger,
    simulate_arrays,
)
from architectures_15m.costs import DEFAULT_COSTS, CostModel15m
from architectures_15m.features import (
    NO_SHIFT,
    FeatureBundle15m,
    compute_features,
    entry_mask,
    validate_frame,
)
from architectures_15m.metrics import (
    EMPTY_METRICS,
    Metrics15m,
    combine_metrics,
    compute_metrics,
    wfo_efficiency,
)
from architectures_15m.params import ParamSet15m, iter_param_sets
from architectures_15m.thresholds import (
    DEFAULT_N_FOLDS,
    DEFAULT_STAGE_TOP,
    DEFAULT_WF_SPLIT,
    GATE,
    MIN_TRAIN_TRADES,
    GateThresholds15m,
)


@dataclass(frozen=True)
class Window15m:
    """One anchored fold."""

    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def iter_anchored_windows(
    n_bars: int,
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    train_frac: float = DEFAULT_WF_SPLIT,
) -> list[Window15m]:
    """Anchored expanding walk-forward folds.

    Same construction as ``engine.optimize.iter_anchored_windows``, reimplemented
    here to keep the package free of 4h imports.
    """
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac!r}")
    if n_bars < 2:
        raise ValueError(f"need at least 2 bars, got {n_bars}")

    initial_train_end = int(n_bars * train_frac)
    if initial_train_end <= 0 or initial_train_end >= n_bars:
        raise ValueError(
            f"split produced empty OOS region: n={n_bars} train_frac={train_frac}"
        )

    oos_len = n_bars - initial_train_end
    if oos_len < n_folds:
        raise ValueError(
            f"not enough OOS bars ({oos_len}) for n_folds={n_folds}; "
            f"reduce folds or train_frac"
        )

    base = oos_len // n_folds
    remainder = oos_len % n_folds
    windows: list[Window15m] = []
    cursor = initial_train_end
    for fold in range(n_folds):
        span = base + (1 if fold < remainder else 0)
        windows.append(
            Window15m(
                fold=fold,
                train_start=0,
                train_end=cursor,
                test_start=cursor,
                test_end=cursor + span,
            )
        )
        cursor += span
    return windows


@dataclass(frozen=True)
class FoldOutcome:
    """In-sample and out-of-sample metrics for one fold."""

    fold: int
    train: Metrics15m
    test: Metrics15m

    def as_dict(self) -> dict[str, Any]:
        return {
            "fold": self.fold,
            "train": self.train.to_dict(),
            "test": self.test.to_dict(),
        }


@dataclass(frozen=True)
class Candidate15m:
    """One parameter set evaluated across every fold."""

    params: ParamSet15m
    train: Metrics15m
    test: Metrics15m
    folds: list[FoldOutcome]
    stability_frac: float
    wfo_efficiency: float
    gate_pass: bool
    gate_reasons: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "params": self.params.to_dict(),
            "is_metrics": self.train.to_dict(),
            "oos_metrics": self.test.to_dict(),
            "folds": [fold.as_dict() for fold in self.folds],
            "stability_frac": self.stability_frac,
            "wfo_efficiency": self.wfo_efficiency,
            "gate_pass": "PASS" if self.gate_pass else "FAIL",
            "gate_reasons": list(self.gate_reasons),
        }


@dataclass(frozen=True)
class SelectionSpread15m:
    """OOS expectancy distribution across the shortlist the winner came from.

    Quantifies selection-on-the-test-set. A winner far above the shortlist median
    is a maximum over many trials, not an unbiased estimate — and that alone can
    push ``wfo_efficiency`` above 1 with no leakage anywhere.
    """

    n_candidates: int
    winner_expectancy_r: float
    median_expectancy_r: float
    p90_expectancy_r: float
    max_expectancy_r: float
    min_expectancy_r: float
    winner_minus_median: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WfoRun15m:
    """Result of one complete walk-forward optimization."""

    symbol: str
    exit_mode: str
    feature_shift: int
    n_bars: int
    grid_size: int
    stage_top: int
    n_folds: int
    train_frac: float
    windows: list[Window15m]
    candidates: list[Candidate15m]
    selection_spread: SelectionSpread15m | None
    costs: CostModel15m
    gate: GateThresholds15m
    elapsed_s: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def best(self) -> Candidate15m | None:
        return self.candidates[0] if self.candidates else None

    def as_dict(self, *, top: int = 5) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "exit_mode": self.exit_mode,
            "feature_shift": self.feature_shift,
            "n_bars": self.n_bars,
            "grid_size": self.grid_size,
            "stage_top": self.stage_top,
            "n_folds": self.n_folds,
            "train_frac": self.train_frac,
            "windows": [window.as_dict() for window in self.windows],
            "candidates": [c.as_dict() for c in self.candidates[:top]],
            "selection_spread": (
                self.selection_spread.as_dict() if self.selection_spread else None
            ),
            "costs": self.costs.as_dict(),
            "gate": asdict(self.gate),
            "elapsed_s": self.elapsed_s,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


def apply_gate(
    oos: Metrics15m,
    stability_frac: float,
    gate: GateThresholds15m = GATE,
) -> tuple[bool, list[str]]:
    """Evaluate the unchanged OOS gate. Returns ``(passed, failure_reasons)``.

    Four independent conditions, all of which must hold. Nothing here is
    negotiable: if a candidate needs one of these relaxed, the correct outcome is
    a rejection.
    """
    reasons: list[str] = []
    floor = gate.effective_min_oos_trades
    if oos.n_trades < floor:
        reasons.append(f"OOS trades {oos.n_trades} < {floor}")
    if not oos.expectancy_r > gate.min_expectancy_r:
        reasons.append(
            f"OOS expectancy {oos.expectancy_r:.4f}R <= {gate.min_expectancy_r}"
        )
    if oos.max_drawdown_pct > gate.max_oos_drawdown_pct:
        reasons.append(
            f"OOS max drawdown {oos.max_drawdown_pct:.2f}% > "
            f"{gate.max_oos_drawdown_pct}%"
        )
    if stability_frac < gate.min_stability_frac:
        reasons.append(
            f"fold stability {stability_frac:.2f} < {gate.min_stability_frac}"
        )
    return (not reasons), reasons


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


# Warm-up handling under slicing
# ------------------------------
# The entry mask is computed once over the *whole* frame, where the warm-up
# prefix is expressed in whole-frame indices and already suppressed. Slicing that
# mask to a fold therefore carries the suppression with it, and no per-fold
# warm-up rebasing is needed. Feature arrays are sliced as plain views purely so
# the backtest kernel can read ATR at the right offset.


@dataclass
class _Evaluator:
    """Holds the per-frame state a grid sweep reuses.

    OHLC is converted to numpy exactly once. Everything downstream works on
    *views* of those arrays, so a fold evaluation copies nothing but its own
    entry mask — without this, a 10k-set grid spends most of its time in
    ``DataFrame.to_numpy``.
    """

    df: pd.DataFrame
    costs: CostModel15m
    shift: int
    initial_equity: float
    risk_per_trade_frac: float
    _bundles: dict[tuple[int, ...], FeatureBundle15m] = field(default_factory=dict)
    _buffers: TradeBuffers | None = None
    _mask: np.ndarray | None = None
    _ohlc: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def ohlc(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._ohlc is None:
            self._ohlc = (
                np.ascontiguousarray(self.df["open"].to_numpy(dtype=np.float64)),
                np.ascontiguousarray(self.df["high"].to_numpy(dtype=np.float64)),
                np.ascontiguousarray(self.df["low"].to_numpy(dtype=np.float64)),
                np.ascontiguousarray(self.df["close"].to_numpy(dtype=np.float64)),
            )
        return self._ohlc

    def bundle(self, params: ParamSet15m) -> FeatureBundle15m:
        key = params.feature_key
        bundle = self._bundles.get(key)
        if bundle is None:
            bundle = compute_features(self.df, key, shift=self.shift)
            self._bundles[key] = bundle
        return bundle

    def full_mask(self, params: ParamSet15m) -> np.ndarray:
        """Entry mask over the whole frame, reusing one scratch buffer."""
        n = len(self.df)
        if self._mask is None or self._mask.shape[0] != n:
            self._mask = np.zeros(n, dtype=np.bool_)
        return entry_mask(self.df, self.bundle(params), params, self.costs, out=self._mask)

    def run_slice(
        self,
        params: ParamSet15m,
        mask: np.ndarray,
        start: int,
        stop: int,
    ) -> TradeLedger:
        open_, high, low, close = self.ohlc()
        bundle = self.bundle(params)
        sub_mask = np.array(mask[start:stop], dtype=np.bool_)
        if sub_mask.shape[0] > 0:
            # The final bar of a slice has no next bar to fill against.
            sub_mask[-1] = False
        if self._buffers is None:
            self._buffers = TradeBuffers(max(len(self.df) // 2 + 1, 16))
        return simulate_arrays(
            open_[start:stop],
            high[start:stop],
            low[start:stop],
            close[start:stop],
            bundle.atr[start:stop],
            bundle.atr_pct[start:stop],
            sub_mask,
            params,
            self.costs,
            initial_equity=self.initial_equity,
            risk_per_trade_frac=self.risk_per_trade_frac,
            buffers=self._buffers,
        )

    def clear_bundles(self) -> None:
        self._bundles.clear()


def _stability_frac(folds: Sequence[FoldOutcome]) -> float:
    """Fraction of OOS folds that were individually profitable."""
    scored = [fold for fold in folds if fold.test.n_trades > 0]
    if not scored:
        return 0.0
    winners = sum(1 for fold in scored if fold.test.expectancy_r > 0.0)
    return winners / len(folds)


def _selection_spread(pool: Sequence[Candidate15m]) -> SelectionSpread15m | None:
    if not pool:
        return None
    values = np.array([c.test.expectancy_r for c in pool], dtype=np.float64)
    winner = float(pool[0].test.expectancy_r)
    median = float(np.median(values))
    return SelectionSpread15m(
        n_candidates=int(values.shape[0]),
        winner_expectancy_r=winner,
        median_expectancy_r=median,
        p90_expectancy_r=float(np.percentile(values, 90)),
        max_expectancy_r=float(values.max()),
        min_expectancy_r=float(values.min()),
        winner_minus_median=winner - median,
    )


def _final_key(candidate: Candidate15m) -> tuple[float, float, float, str]:
    """Rank by OOS expectancy, then stability, then OOS profit factor.

    Same ordering philosophy as the 4h ``_final_key``. See the module docstring
    on selection bias — this is the source of it, kept for parity and measured
    rather than removed.
    """
    profit_factor = candidate.test.profit_factor
    if math.isinf(profit_factor):
        profit_factor = 1e9
    return (
        -candidate.test.expectancy_r,
        -candidate.stability_frac,
        -profit_factor,
        candidate.params.fingerprint(),
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def walk_forward_optimize_15m(
    df: pd.DataFrame,
    exit_mode: str,
    *,
    symbol: str = "",
    costs: CostModel15m = DEFAULT_COSTS,
    gate: GateThresholds15m = GATE,
    n_folds: int = DEFAULT_N_FOLDS,
    train_frac: float = DEFAULT_WF_SPLIT,
    stage_top: int = DEFAULT_STAGE_TOP,
    feature_shift: int = NO_SHIFT,
    grid: dict[str, list[Any]] | None = None,
    top: int = 25,
    initial_equity: float = DEFAULT_INITIAL_EQUITY,
    risk_per_trade_frac: float = DEFAULT_RISK_PER_TRADE_FRAC,
    param_sets: Iterable[ParamSet15m] | None = None,
    progress: Any | None = None,
) -> WfoRun15m:
    """Run the full two-stage walk-forward optimization for one architecture.

    ``param_sets`` overrides the grid entirely — used by the fixed-parameter
    leakage probe and the cost-sensitivity sweep, which evaluate one known
    configuration rather than searching.
    """
    import time

    started = time.perf_counter()
    validate_frame(df)
    n_bars = len(df)
    windows = iter_anchored_windows(n_bars, n_folds=n_folds, train_frac=train_frac)

    evaluator = _Evaluator(
        df=df,
        costs=costs,
        shift=feature_shift,
        initial_equity=initial_equity,
        risk_per_trade_frac=risk_per_trade_frac,
    )

    candidates_in = (
        list(param_sets) if param_sets is not None else list(iter_param_sets(exit_mode, grid))
    )
    grid_size = len(candidates_in)
    notes: list[str] = []

    # --- Stage 1: score the grid on fold 0's training slice ----------------
    fold0 = windows[0]
    shortlist: list[ParamSet15m] = []
    if param_sets is not None or grid_size <= stage_top:
        shortlist = candidates_in
        if param_sets is None:
            notes.append(
                f"grid of {grid_size} is at or below stage_top={stage_top}; "
                "stage-1 screening skipped"
            )
    else:
        scored: list[tuple[float, float, str, ParamSet15m]] = []
        for index, params in enumerate(candidates_in):
            mask = evaluator.full_mask(params)
            ledger = evaluator.run_slice(params, mask, fold0.train_start, fold0.train_end)
            if ledger.n_trades < MIN_TRAIN_TRADES:
                continue
            metrics = compute_metrics(ledger)
            if metrics.expectancy_r <= 0.0:
                continue
            profit_factor = metrics.profit_factor
            if math.isinf(profit_factor):
                profit_factor = 1e9
            scored.append(
                (-metrics.expectancy_r, -profit_factor, params.fingerprint(), params)
            )
            if progress is not None and index % 500 == 0:
                progress(f"stage1 {index}/{grid_size} kept={len(scored)}")
        scored.sort(key=lambda item: item[:3])
        shortlist = [item[3] for item in scored[:stage_top]]
        notes.append(
            f"stage 1: {len(scored)} of {grid_size} parameter sets reached "
            f"{MIN_TRAIN_TRADES} in-sample trades with positive expectancy; "
            f"top {len(shortlist)} advanced"
        )

    # --- Stage 2: full walk-forward for the shortlist ----------------------
    evaluated: list[Candidate15m] = []
    for index, params in enumerate(shortlist):
        mask = evaluator.full_mask(params)
        folds: list[FoldOutcome] = []
        train_ledgers: list[TradeLedger] = []
        test_ledgers: list[TradeLedger] = []
        for window in windows:
            train_ledger = evaluator.run_slice(
                params, mask, window.train_start, window.train_end
            )
            test_ledger = evaluator.run_slice(
                params, mask, window.test_start, window.test_end
            )
            train_ledgers.append(train_ledger)
            test_ledgers.append(test_ledger)
            folds.append(
                FoldOutcome(
                    fold=window.fold,
                    train=compute_metrics(train_ledger),
                    test=compute_metrics(test_ledger),
                )
            )

        train_metrics = combine_metrics(train_ledgers)
        test_metrics = combine_metrics(test_ledgers)
        if test_metrics is EMPTY_METRICS and train_metrics is EMPTY_METRICS:
            continue
        stability = _stability_frac(folds)
        passed, reasons = apply_gate(test_metrics, stability, gate)
        evaluated.append(
            Candidate15m(
                params=params,
                train=train_metrics,
                test=test_metrics,
                folds=folds,
                stability_frac=stability,
                wfo_efficiency=wfo_efficiency(
                    train_metrics.expectancy_r, test_metrics.expectancy_r
                ),
                gate_pass=passed,
                gate_reasons=reasons,
            )
        )
        if progress is not None and index % 25 == 0:
            progress(f"stage2 {index}/{len(shortlist)}")

    # Gate-passing candidates are ranked first; if none pass, the full pool is
    # ranked so the report can still say how close the best attempt came.
    passing = [c for c in evaluated if c.gate_pass]
    pool = passing if passing else evaluated
    pool.sort(key=_final_key)
    if not passing and evaluated:
        notes.append(
            "no candidate cleared the gate; the ranked pool below is reported for "
            "diagnosis only and must not be treated as validated"
        )

    return WfoRun15m(
        symbol=symbol,
        exit_mode=exit_mode,
        feature_shift=feature_shift,
        n_bars=n_bars,
        grid_size=grid_size,
        stage_top=stage_top,
        n_folds=n_folds,
        train_frac=train_frac,
        windows=windows,
        candidates=pool[:top],
        selection_spread=_selection_spread(pool),
        costs=costs,
        gate=gate,
        elapsed_s=time.perf_counter() - started,
        notes=notes,
    )


def evaluate_fixed_params(
    df: pd.DataFrame,
    params: ParamSet15m,
    *,
    symbol: str = "",
    costs: CostModel15m = DEFAULT_COSTS,
    gate: GateThresholds15m = GATE,
    n_folds: int = DEFAULT_N_FOLDS,
    train_frac: float = DEFAULT_WF_SPLIT,
    feature_shift: int = NO_SHIFT,
    initial_equity: float = DEFAULT_INITIAL_EQUITY,
    risk_per_trade_frac: float = DEFAULT_RISK_PER_TRADE_FRAC,
) -> Candidate15m | None:
    """Evaluate exactly one parameter set across the folds — no selection.

    This is the primitive behind both the fixed-parameter leakage probe and the
    cost-sensitivity sweep: nothing is re-chosen, so any metric change is
    attributable to the one variable that moved.
    """
    run = walk_forward_optimize_15m(
        df,
        params.exit_mode,
        symbol=symbol,
        costs=costs,
        gate=gate,
        n_folds=n_folds,
        train_frac=train_frac,
        feature_shift=feature_shift,
        param_sets=[params],
        top=1,
        initial_equity=initial_equity,
        risk_per_trade_frac=risk_per_trade_frac,
    )
    return run.best


__all__ = [
    "Candidate15m",
    "FoldOutcome",
    "SelectionSpread15m",
    "WfoRun15m",
    "Window15m",
    "apply_gate",
    "evaluate_fixed_params",
    "iter_anchored_windows",
    "walk_forward_optimize_15m",
]
