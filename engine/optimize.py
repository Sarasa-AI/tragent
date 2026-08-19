"""Walk-forward optimization for ATR strategies with anti-overfit guardrails."""

from __future__ import annotations

import csv
import itertools
import json
import math
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from engine.backtest.atr_engine import Backtester
from engine.backtest.atr_types import AtrBacktestResult
from engine.backtest.exits import warmup_numba_compilers
from engine.backtest.metrics import (  # noqa: I001
    expectancy_r as mean_expectancy_r,
)
from engine.backtest.metrics import (
    max_drawdown_pct,
    profit_factor_from_pnls,
)
from engine.feature_shift import NO_SHIFT, validate_feature_shift
from engine.regime_filter import apply_regime_thresholds, compute_regime_components
from engine.strategies.donchian_atr import PARAM_GRID as DONCHIAN_PARAM_GRID
from engine.strategies.donchian_atr import DonchianAtrStrategy
from engine.strategies.ema_rsi import EmaRsiStrategy

MIN_TRAIN_TRADES = 15
MIN_OOS_TRADES = 30
MAX_OOS_DRAWDOWN_PCT = 25.0
MIN_STABILITY_FRAC = 0.6
OVERFIT_RATIO_THRESHOLD = 0.5
DEFAULT_WF_SPLIT = 0.6
DEFAULT_N_FOLDS = 5
DEFAULT_STAGE_TOP = 200
FIXED_RR_CANONICAL_TRAIL = 2.0
# partial_tp scales out at fixed RR=1.0; ``rr`` does not affect exits — canonicalize.
PARTIAL_TP_CANONICAL_RR = 2.0
# Cap parallel workers to avoid OOM / IPC deadlock when flooding ProcessPoolExecutor
# with large OHLCV frames (esp. Architecture D / partial_tp on ~18k bars).
MAX_OPTIMIZE_WORKERS = 6
FLAG_OK = "OK"
FLAG_OVERFIT = "OVERFITTED / SUSPECT"
FLAG_ROBUST = "ROBUST"
FLAG_REJECTED = "REJECTED"

EMA_RSI_WFO_GRID: dict[str, list[float | int]] = {
    "tp_atr_mult": [1.5, 2.0, 2.5, 3.0],
    "sl_atr_mult": [1.0, 1.25, 1.5, 2.0],
    "ema_fast": [8, 12, 16],
    "ema_slow": [21, 34, 50],
    "rsi_period": [14],
    "rsi_entry_threshold": [45, 50, 55],
}

_EMA_RSI_PARAM_KEYS: tuple[str, ...] = (
    "tp_atr_mult",
    "sl_atr_mult",
    "ema_fast",
    "ema_slow",
    "rsi_period",
    "rsi_entry_threshold",
)

# Back-compat alias used by older tests / callers.
_PARAM_KEYS = _EMA_RSI_PARAM_KEYS

DONCHIAN_ATR_WFO_GRID: dict[str, list[float | int | str]] = dict(DONCHIAN_PARAM_GRID)

_DONCHIAN_ATR_PARAM_KEYS: tuple[str, ...] = (
    "donchian_period",
    "atr_period",
    "atr_mult_sl",
    "rr",
    "side",
    "adx_threshold",
    "vol_percentile_min",
    "exit_mode",
    "atr_mult_trail",
)

SUPPORTED_WFO_STRATEGIES = frozenset({"ema_rsi", "donchian_atr"})

ARCHITECTURE_LABELS: dict[str, str] = {
    "baseline_no_regime_fixed_rr": "a) Baseline Donchian ATR (no regime, fixed_rr)",
    "regime_fixed_rr": "b) Donchian ATR + Regime (fixed_rr)",
    "regime_chandelier": "c) Donchian ATR + Regime + Chandelier",
    "regime_partial_tp": "d) Donchian ATR + Regime + Partial TP",
}

ARCHITECTURE_ARM_LETTER: dict[str, str] = {
    "baseline_no_regime_fixed_rr": "a",
    "regime_fixed_rr": "b",
    "regime_chandelier": "c",
    "regime_partial_tp": "d",
}


@dataclass(frozen=True)
class ParamSet:
    """Public WFO parameter names for ema_rsi (mapped to strategy / Backtester)."""

    tp_atr_mult: float
    sl_atr_mult: float
    ema_fast: int
    ema_slow: int
    rsi_period: int
    rsi_entry_threshold: float

    def fingerprint(self) -> str:
        return repr(
            (
                self.tp_atr_mult,
                self.sl_atr_mult,
                self.ema_fast,
                self.ema_slow,
                self.rsi_period,
                self.rsi_entry_threshold,
            )
        )


@dataclass(frozen=True)
class DonchianAtrParamSet:
    """WFO parameters for donchian_atr (risk params map onto Backtester)."""

    donchian_period: int
    atr_period: int
    atr_mult_sl: float
    rr: float
    side: str = "long_only"
    adx_threshold: float = 25.0
    vol_percentile_min: float = 0.5
    exit_mode: str = "fixed_rr"
    atr_mult_trail: float = 2.0

    def fingerprint(self) -> str:
        # atr_mult_trail is inactive under fixed_rr — exclude from identity.
        trail = (
            None
            if self.exit_mode == "fixed_rr"
            else float(self.atr_mult_trail)
        )
        # rr is inactive under partial_tp (fixed 1R scale-out) — exclude.
        rr = (
            None
            if self.exit_mode == "partial_tp"
            else float(self.rr)
        )
        return repr(
            (
                self.donchian_period,
                self.atr_period,
                self.atr_mult_sl,
                rr,
                self.side,
                self.adx_threshold,
                self.vol_percentile_min,
                self.exit_mode,
                trail,
            )
        )


AnyParamSet = ParamSet | DonchianAtrParamSet


@dataclass(frozen=True)
class WindowMetrics:
    n_trades: int
    win_rate: float
    expectancy_r: float
    max_drawdown_pct: float
    profit_factor: float


@dataclass(frozen=True)
class WfoWindow:
    """One anchored walk-forward fold (bar index ranges, end exclusive)."""

    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


@dataclass
class WfoCandidate:
    params: AnyParamSet
    train: WindowMetrics
    neighbor_score: float
    test: WindowMetrics | None = None
    overfit_ratio: float = float("nan")
    flag: str = FLAG_OK
    stability_score: float = 0.0
    stability_frac: float = 0.0
    wfo_efficiency: float = float("nan")
    fold_oos: list[WindowMetrics] = field(default_factory=list)
    architecture: str = ""


def split_walk_forward(
    df: pd.DataFrame,
    train_frac: float = DEFAULT_WF_SPLIT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological bar split into in-sample (train) and out-of-sample (test)."""
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac!r}")
    n = len(df)
    if n < 2:
        raise ValueError(f"need at least 2 bars to split, got {n}")
    split_idx = int(n * train_frac)
    if split_idx <= 0 or split_idx >= n:
        raise ValueError(
            f"split produced empty window: n={n} train_frac={train_frac} split_idx={split_idx}"
        )
    train = df.iloc[:split_idx].reset_index(drop=True)
    test = df.iloc[split_idx:].reset_index(drop=True)
    return train, test


def iter_anchored_windows(
    n_bars: int,
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    train_frac: float = DEFAULT_WF_SPLIT,
) -> list[WfoWindow]:
    """
    Anchored expanding walk-forward folds.

    The first ``train_frac`` of bars is the initial train-only region. The
    remaining bars are split into ``n_folds`` contiguous OOS segments. Fold ``k``
    trains on ``[0, test_start_k)`` and tests on ``[test_start_k, test_end_k)``.

    With ``n_folds=1`` this matches the classic single 60/40 split.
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
    rem = oos_len % n_folds
    windows: list[WfoWindow] = []
    cursor = initial_train_end
    for fold in range(n_folds):
        span = base + (1 if fold < rem else 0)
        test_start = cursor
        test_end = cursor + span
        windows.append(
            WfoWindow(
                fold=fold,
                train_start=0,
                train_end=test_start,
                test_start=test_start,
                test_end=test_end,
            )
        )
        cursor = test_end
    return windows


def iter_wfo_windows(
    df: pd.DataFrame,
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    train_frac: float = DEFAULT_WF_SPLIT,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Plan-facing alias: return ``(train_df, test_df)`` pairs for anchored folds.

    See ``iter_anchored_windows`` for index geometry.
    """
    windows = iter_anchored_windows(len(df), n_folds=n_folds, train_frac=train_frac)
    out: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for w in windows:
        train = df.iloc[w.train_start : w.train_end].reset_index(drop=True)
        test = df.iloc[w.test_start : w.test_end].reset_index(drop=True)
        out.append((train, test))
    return out


def _metrics_from_result(result: AtrBacktestResult) -> WindowMetrics:
    return WindowMetrics(
        n_trades=int(result.total_trades),
        win_rate=float(result.win_rate),
        expectancy_r=float(result.expectancy_r),
        max_drawdown_pct=float(result.max_drawdown_pct),
        profit_factor=float(result.profit_factor),
    )


def _metrics_from_trade_lists(
    r_multiples: Sequence[float],
    pnls: Sequence[float],
    equity_curve: Sequence[float],
) -> WindowMetrics:
    n = len(r_multiples)
    if n == 0:
        return WindowMetrics(
            n_trades=0,
            win_rate=0.0,
            expectancy_r=0.0,
            max_drawdown_pct=0.0,
            profit_factor=0.0,
        )
    wins = sum(1 for r in r_multiples if r > 0.0)
    return WindowMetrics(
        n_trades=n,
        win_rate=wins / n,
        expectancy_r=float(mean_expectancy_r(r_multiples)),
        max_drawdown_pct=float(max_drawdown_pct(list(equity_curve))) if equity_curve else 0.0,
        profit_factor=float(profit_factor_from_pnls(pnls)),
    )


def aggregate_window_metrics(metrics_list: Sequence[WindowMetrics]) -> WindowMetrics:
    """Trade-weighted aggregation of summary metrics across folds."""
    nonempty = [m for m in metrics_list if m.n_trades > 0]
    if not nonempty:
        return WindowMetrics(
            n_trades=0,
            win_rate=0.0,
            expectancy_r=0.0,
            max_drawdown_pct=0.0,
            profit_factor=0.0,
        )
    total_n = sum(m.n_trades for m in nonempty)
    wr = sum(m.win_rate * m.n_trades for m in nonempty) / total_n
    er = sum(m.expectancy_r * m.n_trades for m in nonempty) / total_n
    mdd = max(m.max_drawdown_pct for m in nonempty)
    finite_pf = [
        (m.profit_factor, m.n_trades)
        for m in nonempty
        if math.isfinite(m.profit_factor)
    ]
    if not finite_pf:
        # All infinite PF with trades → still inf
        pf = math.inf if any(math.isinf(m.profit_factor) for m in nonempty) else 0.0
    else:
        pf = sum(p * n for p, n in finite_pf) / sum(n for _, n in finite_pf)
    return WindowMetrics(
        n_trades=total_n,
        win_rate=float(wr),
        expectancy_r=float(er),
        max_drawdown_pct=float(mdd),
        profit_factor=float(pf),
    )


def oos_stability_frac(fold_metrics: Sequence[WindowMetrics]) -> float:
    """Fraction of OOS folds with positive E[R] (empty → 0)."""
    if not fold_metrics:
        return 0.0
    return sum(1 for m in fold_metrics if m.expectancy_r > 0.0) / len(fold_metrics)


def parameter_stability_score(fold_expectancies: Sequence[float]) -> float:
    """
    Stability across rolling windows.

    Combines the fraction of folds with positive E[R] and an inverse-dispersion
    term so isolated spikes score lower than consistent plateaus.
    """
    ers = [float(x) for x in fold_expectancies]
    if not ers:
        return 0.0
    positive_frac = sum(1 for e in ers if e > 0.0) / len(ers)
    if len(ers) == 1:
        return positive_frac
    std = statistics.pstdev(ers)
    dispersion = 1.0 / (1.0 + abs(std))
    return 0.5 * positive_frac + 0.5 * dispersion


def passes_oos_robustness(
    oos: WindowMetrics,
    *,
    min_oos_trades: int = MIN_OOS_TRADES,
    max_oos_dd_pct: float = MAX_OOS_DRAWDOWN_PCT,
    stability_frac: float = 1.0,
    min_stability_frac: float = MIN_STABILITY_FRAC,
) -> bool:
    """Strict OOS gates: n >= min, E[R] > 0, MDD <= max, stability >= min."""
    return (
        oos.n_trades >= min_oos_trades
        and oos.expectancy_r > 0.0
        and oos.max_drawdown_pct <= max_oos_dd_pct
        and stability_frac >= min_stability_frac
    )


def wfo_efficiency_ratio(train_er: float, test_er: float) -> float:
    """OOS E[R] / IS E[R]; NaN when IS expectancy is non-positive."""
    if train_er <= 0.0:
        return float("nan")
    return test_er / train_er


def _default_grid(strategy: str) -> dict[str, list[Any]]:
    if strategy == "ema_rsi":
        return dict(EMA_RSI_WFO_GRID)
    if strategy == "donchian_atr":
        return dict(DONCHIAN_ATR_WFO_GRID)
    raise ValueError(f"unsupported strategy for WFO: {strategy!r}")


def _param_keys(strategy: str) -> tuple[str, ...]:
    if strategy == "ema_rsi":
        return _EMA_RSI_PARAM_KEYS
    if strategy == "donchian_atr":
        return _DONCHIAN_ATR_PARAM_KEYS
    raise ValueError(f"unsupported strategy for WFO: {strategy!r}")


def run_atr_backtest(
    df: pd.DataFrame,
    params: AnyParamSet,
    *,
    strategy: str = "ema_rsi",
    use_regime_filter: bool = True,
    initial_balance: float = 10_000.0,
    fee_pct: float = 0.00075,
    slippage_pct: float = 0.0005,
    risk_per_trade_pct: float = 1.0,
    atr_period: int = 14,
    regime_mask: pd.Series | None = None,
    feature_shift: int = NO_SHIFT,
) -> AtrBacktestResult:
    """Run ATR-risk backtest for one parameter set on ``df``.

    ``feature_shift`` delays every derived input by that many bars (leakage
    validation only — see ``engine.feature_shift``). When a ``regime_mask`` is
    supplied it must already carry the same shift; ``_donchian_regime_mask_cache``
    handles that for the WFO path.
    """
    shift = validate_feature_shift(feature_shift)
    if isinstance(params, DonchianAtrParamSet) or strategy == "donchian_atr":
        if not isinstance(params, DonchianAtrParamSet):
            raise TypeError(
                f"donchian_atr requires DonchianAtrParamSet, got {type(params).__name__}"
            )
        strat = DonchianAtrStrategy(
            donchian_period=int(params.donchian_period),
            atr_period=int(params.atr_period),
            atr_mult_sl=float(params.atr_mult_sl),
            rr=float(params.rr),
            side=str(params.side),
            adx_threshold=float(params.adx_threshold),
            vol_percentile_min=float(params.vol_percentile_min),
            use_regime_filter=use_regime_filter,
            exit_mode=str(params.exit_mode),
            atr_mult_trail=float(params.atr_mult_trail),
            feature_shift=shift,
        )
        bt = Backtester(
            strat,
            initial_balance=initial_balance,
            fee_pct=fee_pct,
            slippage_pct=slippage_pct,
            risk_per_trade_pct=risk_per_trade_pct,
            atr_period=int(params.atr_period),
            sl_atr_mult=float(params.atr_mult_sl),
            tp_atr_mult=float(params.atr_mult_sl) * float(params.rr),
            exit_mode=params.exit_mode,  # type: ignore[arg-type]
            atr_mult_trail=float(params.atr_mult_trail),
            feature_shift=shift,
        )
        return bt.run(df, regime_mask=regime_mask)

    if not isinstance(params, ParamSet):
        raise TypeError(f"ema_rsi requires ParamSet, got {type(params).__name__}")
    strat = EmaRsiStrategy(
        fast_ema=int(params.ema_fast),
        slow_ema=int(params.ema_slow),
        rsi_period=int(params.rsi_period),
        rsi_buy_threshold=float(params.rsi_entry_threshold),
        use_regime_filter=use_regime_filter,
    )
    bt = Backtester(
        strat,
        initial_balance=initial_balance,
        fee_pct=fee_pct,
        slippage_pct=slippage_pct,
        risk_per_trade_pct=risk_per_trade_pct,
        atr_period=atr_period,
        sl_atr_mult=float(params.sl_atr_mult),
        tp_atr_mult=float(params.tp_atr_mult),
        feature_shift=shift,
    )
    return bt.run(df)


def _param_set_from_combo(combo: Mapping[str, Any]) -> ParamSet:
    return ParamSet(
        tp_atr_mult=float(combo["tp_atr_mult"]),
        sl_atr_mult=float(combo["sl_atr_mult"]),
        ema_fast=int(combo["ema_fast"]),
        ema_slow=int(combo["ema_slow"]),
        rsi_period=int(combo["rsi_period"]),
        rsi_entry_threshold=float(combo["rsi_entry_threshold"]),
    )


def _donchian_param_set_from_combo(combo: Mapping[str, Any]) -> DonchianAtrParamSet:
    exit_mode = str(combo.get("exit_mode", "fixed_rr"))
    trail = float(combo.get("atr_mult_trail", FIXED_RR_CANONICAL_TRAIL))
    rr = float(combo["rr"])
    if exit_mode == "fixed_rr":
        trail = FIXED_RR_CANONICAL_TRAIL
    if exit_mode == "partial_tp":
        # Scale-out target is hard-coded at RR=1.0; rr does not change exits.
        rr = PARTIAL_TP_CANONICAL_RR
    return DonchianAtrParamSet(
        donchian_period=int(combo["donchian_period"]),
        atr_period=int(combo["atr_period"]),
        atr_mult_sl=float(combo["atr_mult_sl"]),
        rr=rr,
        side=str(combo["side"]),
        adx_threshold=float(combo["adx_threshold"]),
        vol_percentile_min=float(combo["vol_percentile_min"]),
        exit_mode=exit_mode,
        atr_mult_trail=trail,
    )


def _donchian_regime_mask_cache(
    df: pd.DataFrame,
    grid: Mapping[str, Sequence[Any]],
    *,
    feature_shift: int = NO_SHIFT,
) -> dict[tuple[float, float], pd.Series]:
    """Precompute regime masks for each unique threshold pair in the grid."""
    components = compute_regime_components(df, feature_shift=feature_shift)
    adx_vals = grid.get("adx_threshold", [25.0])
    vol_vals = grid.get("vol_percentile_min", [0.5])
    cache: dict[tuple[float, float], pd.Series] = {}
    for adx_th in adx_vals:
        for vol_min in vol_vals:
            key = (float(adx_th), float(vol_min))
            cache[key] = apply_regime_thresholds(
                components,
                adx_threshold=key[0],
                vol_percentile_min=key[1],
            )
    return cache


def _regime_mask_for_params(
    params: AnyParamSet,
    cache: Mapping[tuple[float, float], pd.Series] | None,
) -> pd.Series | None:
    if cache is None or not isinstance(params, DonchianAtrParamSet):
        return None
    return cache.get((float(params.adx_threshold), float(params.vol_percentile_min)))


def iter_param_grid(
    grid: Mapping[str, Sequence[Any]] | None = None,
    *,
    strategy: str = "ema_rsi",
) -> list[AnyParamSet]:
    """
    Expand a grid dict into parameter sets for the given strategy.

    For ``donchian_atr`` / ``fixed_rr``, inactive ``atr_mult_trail`` values are
    deduplicated to a single canonical trail. For ``partial_tp``, inactive
    ``rr`` values are deduplicated (scale-out is fixed at RR=1.0). Default
    multi-mode grid → 6,156 unique sets (was 8,748 before partial_tp rr dedupe).
    """
    g = dict(grid) if grid is not None else _default_grid(strategy)
    if strategy == "donchian_atr":
        g.setdefault("exit_mode", ["fixed_rr"])
        g.setdefault("atr_mult_trail", [FIXED_RR_CANONICAL_TRAIL])
    keys = list(_param_keys(strategy))
    missing = [k for k in keys if k not in g]
    if missing:
        raise ValueError(f"grid missing keys: {missing}")
    value_lists = [list(g[k]) for k in keys]
    out: list[AnyParamSet] = []
    seen: set[str] = set()
    for combo_vals in itertools.product(*value_lists):
        combo = dict(zip(keys, combo_vals, strict=True))
        if strategy == "ema_rsi":
            if int(combo["ema_fast"]) >= int(combo["ema_slow"]):
                continue
            params: AnyParamSet = _param_set_from_combo(combo)
        else:
            params = _donchian_param_set_from_combo(combo)
        fp = params.fingerprint()
        if fp in seen:
            continue
        seen.add(fp)
        out.append(params)
    return out


# Process-pool worker state: OHLCV + kwargs pickled once per worker via initializer
# (avoids flooding the call queue with N copies of a large DataFrame).
_WORKER_DF: pd.DataFrame | None = None
_WORKER_KWARGS: dict[str, Any] | None = None


def _init_eval_worker(df: pd.DataFrame, kwargs: dict[str, Any]) -> None:
    global _WORKER_DF, _WORKER_KWARGS
    # Compile Numba kernels once per worker before tasks arrive (spawn-safe).
    warmup_numba_compilers()
    _WORKER_DF = df
    _WORKER_KWARGS = kwargs


def _run_one_worker_task(params: AnyParamSet) -> tuple[AnyParamSet, WindowMetrics]:
    assert _WORKER_DF is not None and _WORKER_KWARGS is not None
    return _run_one_worker(_WORKER_DF, params, _WORKER_KWARGS)


def _run_one_worker(
    df: pd.DataFrame,
    params: AnyParamSet,
    kwargs: dict[str, Any],
) -> tuple[AnyParamSet, WindowMetrics]:
    regime_masks = kwargs.get("regime_masks")
    regime_mask = _regime_mask_for_params(params, regime_masks)
    bt_kwargs = {k: v for k, v in kwargs.items() if k != "regime_masks"}
    result = run_atr_backtest(df, params, regime_mask=regime_mask, **bt_kwargs)
    return params, _metrics_from_result(result)


def _resolve_workers(n_jobs: int) -> int:
    """Resolve parallel worker count; ``-1`` → all CPUs, hard-capped at MAX_OPTIMIZE_WORKERS."""
    if n_jobs == -1:
        requested = os.cpu_count() or 1
    elif n_jobs >= 1:
        requested = n_jobs
    else:
        raise ValueError(f"n_jobs must be -1 or >= 1, got {n_jobs}")
    return max(1, min(int(requested), MAX_OPTIMIZE_WORKERS))


def _pool_chunksize(n_tasks: int, workers: int) -> int:
    """Modest chunks keep the IPC queue bounded without starving workers."""
    if n_tasks <= 0 or workers <= 0:
        return 1
    return max(1, n_tasks // (workers * 4))


def evaluate_params_on_train(
    df_train: pd.DataFrame,
    params_list: Sequence[AnyParamSet],
    *,
    strategy: str = "ema_rsi",
    grid: Mapping[str, Sequence[Any]] | None = None,
    n_jobs: int = 1,
    use_regime_filter: bool = True,
    initial_balance: float = 10_000.0,
    fee_pct: float = 0.00075,
    slippage_pct: float = 0.0005,
    risk_per_trade_pct: float = 1.0,
    feature_shift: int = NO_SHIFT,
) -> list[tuple[AnyParamSet, WindowMetrics]]:
    """Evaluate an explicit parameter list on an in-sample window."""
    active_grid = dict(grid) if grid is not None else _default_grid(strategy)
    shift = validate_feature_shift(feature_shift)
    kwargs: dict[str, Any] = {
        "strategy": strategy,
        "use_regime_filter": use_regime_filter,
        "initial_balance": initial_balance,
        "fee_pct": fee_pct,
        "slippage_pct": slippage_pct,
        "risk_per_trade_pct": risk_per_trade_pct,
        "feature_shift": shift,
    }
    if strategy == "donchian_atr" and use_regime_filter:
        kwargs["regime_masks"] = _donchian_regime_mask_cache(
            df_train, active_grid, feature_shift=shift
        )

    workers = _resolve_workers(n_jobs)
    n_params = len(params_list)
    if workers == 1 or n_params <= 1:
        return [_run_one_worker(df_train, p, kwargs) for p in params_list]

    # Main-process JIT before spawn/fork so the parent is warm; workers also
    # warm in ``_init_eval_worker`` (required under multiprocessing spawn).
    warmup_numba_compilers()
    print(
        f"parallel eval: n_params={n_params} workers={workers} "
        f"(n_jobs={n_jobs}, cap={MAX_OPTIMIZE_WORKERS})",
        flush=True,
    )
    try:
        chunksize = _pool_chunksize(n_params, workers)
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_eval_worker,
            initargs=(df_train, kwargs),
        ) as pool:
            # Consume lazily so we can emit progress; the "parallel eval"
            # step can legitimately run for many minutes and silence is
            # indistinguishable from a hang in the logs.
            results: list[tuple[AnyParamSet, WindowMetrics]] = []
            report_every = max(1, n_params // 20)
            t_start = time.perf_counter()
            for res in pool.map(_run_one_worker_task, params_list, chunksize=chunksize):
                results.append(res)
                done = len(results)
                if done % report_every == 0 or done == n_params:
                    elapsed = time.perf_counter() - t_start
                    rate = done / elapsed if elapsed > 0 else 0.0
                    eta = (n_params - done) / rate if rate > 0 else float("inf")
                    print(
                        f"  eval progress: {done}/{n_params} "
                        f"({100.0 * done / n_params:.0f}%) "
                        f"elapsed={elapsed:.0f}s eta={eta:.0f}s",
                        flush=True,
                    )
            return results
    except (PermissionError, OSError) as exc:
        print(
            f"warning: ProcessPoolExecutor unavailable ({exc}); falling back to serial",
            flush=True,
        )
        return [_run_one_worker(df_train, p, kwargs) for p in params_list]


def evaluate_grid_on_train(
    df_train: pd.DataFrame,
    grid: Mapping[str, Sequence[Any]] | None = None,
    *,
    strategy: str = "ema_rsi",
    n_jobs: int = 1,
    use_regime_filter: bool = True,
    initial_balance: float = 10_000.0,
    fee_pct: float = 0.00075,
    slippage_pct: float = 0.0005,
    risk_per_trade_pct: float = 1.0,
    feature_shift: int = NO_SHIFT,
) -> list[tuple[AnyParamSet, WindowMetrics]]:
    """Exhaustive in-sample evaluation over the parameter grid."""
    active_grid = dict(grid) if grid is not None else _default_grid(strategy)
    params_list = iter_param_grid(active_grid, strategy=strategy)
    return evaluate_params_on_train(
        df_train,
        params_list,
        strategy=strategy,
        grid=active_grid,
        n_jobs=n_jobs,
        use_regime_filter=use_regime_filter,
        initial_balance=initial_balance,
        fee_pct=fee_pct,
        slippage_pct=slippage_pct,
        risk_per_trade_pct=risk_per_trade_pct,
        feature_shift=feature_shift,
    )


def _axis_sort_key(value: Any) -> tuple[int, float | str]:
    """Sort grid axis values; numeric first by float, then strings."""
    if isinstance(value, str):
        return (1, value)
    return (0, float(value))


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b


def neighbor_score(
    params: AnyParamSet,
    train_er_by_params: Mapping[AnyParamSet, float],
    grid: Mapping[str, Sequence[Any]] | None = None,
    *,
    strategy: str = "ema_rsi",
) -> float:
    """Fraction of axis-adjacent grid neighbors with positive in-sample E_R."""
    g = dict(grid) if grid is not None else _default_grid(strategy)
    keys = _param_keys(strategy)
    axis_values: dict[str, list[Any]] = {
        k: sorted(set(g[k]), key=_axis_sort_key) for k in keys
    }
    current = asdict(params)
    positive = 0
    total = 0
    for axis in keys:
        # Trail is inactive for fixed_rr — skip that axis for neighbor scoring.
        if (
            strategy == "donchian_atr"
            and axis == "atr_mult_trail"
            and str(current.get("exit_mode", "fixed_rr")) == "fixed_rr"
        ):
            continue
        # rr is inactive for partial_tp (fixed 1R scale-out).
        if (
            strategy == "donchian_atr"
            and axis == "rr"
            and str(current.get("exit_mode", "fixed_rr")) == "partial_tp"
        ):
            continue
        values = axis_values[axis]
        cur_val = current[axis]
        try:
            idx = next(i for i, v in enumerate(values) if _values_equal(v, cur_val))
        except StopIteration:
            continue
        for delta in (-1, 1):
            j = idx + delta
            if j < 0 or j >= len(values):
                continue
            neighbor_dict = dict(current)
            neighbor_dict[axis] = values[j]
            if strategy == "ema_rsi":
                if int(neighbor_dict["ema_fast"]) >= int(neighbor_dict["ema_slow"]):
                    continue
                neighbor: AnyParamSet = _param_set_from_combo(neighbor_dict)
            else:
                neighbor = _donchian_param_set_from_combo(neighbor_dict)
            # Map to the key present in the ER map (deduped fingerprints).
            matched = None
            if neighbor in train_er_by_params:
                matched = neighbor
            else:
                for key in train_er_by_params:
                    if key.fingerprint() == neighbor.fingerprint():
                        matched = key
                        break
            if matched is None:
                continue
            total += 1
            if train_er_by_params[matched] > 0.0:
                positive += 1
    if total == 0:
        return 0.0
    return positive / total


def rank_in_sample(
    results: Sequence[tuple[AnyParamSet, WindowMetrics]],
    *,
    train_er_by_params: Mapping[AnyParamSet, float] | None = None,
    neighbor_scores: Mapping[AnyParamSet, float] | None = None,
    grid: Mapping[str, Sequence[Any]] | None = None,
    strategy: str = "ema_rsi",
    min_trades: int = MIN_TRAIN_TRADES,
    stability_scores: Mapping[AnyParamSet, float] | None = None,
) -> list[tuple[AnyParamSet, WindowMetrics, float]]:
    """Filter by min trades; rank by E_R, stability, then neighbor plateau score."""
    trade_counts = [m.n_trades for _, m in results]
    total = len(trade_counts)
    if total == 0:
        t_min = t_max = t_median = 0
        t_mean = 0.0
        passing = 0
    else:
        t_min = min(trade_counts)
        t_max = max(trade_counts)
        t_median = statistics.median(trade_counts)
        t_mean = statistics.mean(trade_counts)
        passing = sum(1 for n in trade_counts if n >= min_trades)
    filtered = total - passing
    print("=== WFO In-Sample Diagnostics ===")
    print(f"Total Grid Candidates: {total}")
    print(
        f"Train Trades Range: [Min: {t_min} | Max: {t_max} | "
        f"Median: {t_median} | Mean: {t_mean:.1f}]"
    )
    print(f"Candidates Passing Filter (>= {min_trades} trades): {passing}")
    print(f"Candidates Filtered Out (< {min_trades} trades): {filtered}")
    print("=================================")

    er_map = (
        dict(train_er_by_params)
        if train_er_by_params is not None
        else {p: m.expectancy_r for p, m in results}
    )
    scored: list[tuple[AnyParamSet, WindowMetrics, float]] = []
    for params, metrics in results:
        if metrics.n_trades < min_trades:
            continue
        if neighbor_scores is not None and params in neighbor_scores:
            nscore = neighbor_scores[params]
        else:
            nscore = neighbor_score(params, er_map, grid=grid, strategy=strategy)
        scored.append((params, metrics, nscore))

    def _sort_key(
        item: tuple[AnyParamSet, WindowMetrics, float],
    ) -> tuple[float, float, float, str]:
        params, metrics, nscore = item
        stab = (
            float(stability_scores.get(params, 0.0))
            if stability_scores is not None
            else 0.0
        )
        return (-metrics.expectancy_r, -stab, -nscore, params.fingerprint())

    scored.sort(key=_sort_key)
    return scored


def overfit_flag(train_er: float, test_er: float) -> tuple[float, str]:
    """Return (overfit_ratio, flag) for a train/test E_R pair."""
    if train_er <= 0.0:
        return float("nan"), FLAG_OVERFIT
    ratio = test_er / train_er
    if test_er < OVERFIT_RATIO_THRESHOLD * train_er:
        return ratio, FLAG_OVERFIT
    return ratio, FLAG_OK


def _bt_kwargs(
    *,
    strategy: str,
    use_regime_filter: bool,
    initial_balance: float,
    fee_pct: float,
    slippage_pct: float,
    risk_per_trade_pct: float,
    feature_shift: int = NO_SHIFT,
) -> dict[str, Any]:
    return {
        "strategy": strategy,
        "use_regime_filter": use_regime_filter,
        "initial_balance": initial_balance,
        "fee_pct": fee_pct,
        "slippage_pct": slippage_pct,
        "risk_per_trade_pct": risk_per_trade_pct,
        "feature_shift": feature_shift,
    }


def walk_forward_optimize(
    df: pd.DataFrame,
    *,
    strategy: str = "ema_rsi",
    wf_split: float = DEFAULT_WF_SPLIT,
    n_folds: int = DEFAULT_N_FOLDS,
    top: int = 10,
    grid: Mapping[str, Sequence[Any]] | None = None,
    n_jobs: int = 1,
    use_regime_filter: bool = True,
    min_trades: int = MIN_TRAIN_TRADES,
    min_oos_trades: int = MIN_OOS_TRADES,
    max_oos_dd_pct: float = MAX_OOS_DRAWDOWN_PCT,
    apply_robustness_filter: bool = True,
    oos_eval_top: int | None = None,
    stage_top: int = DEFAULT_STAGE_TOP,
    initial_balance: float = 10_000.0,
    fee_pct: float = 0.00075,
    slippage_pct: float = 0.0005,
    risk_per_trade_pct: float = 1.0,
    feature_shift: int = NO_SHIFT,
) -> list[WfoCandidate]:
    """
    Anchored multi-fold walk-forward optimize with OOS aggregation.

    1. Build ``n_folds`` anchored windows from ``wf_split``.
    2. Stage IS search: full grid on fold 0; re-score top ``stage_top`` on
       later folds for cross-window stability (avoids full Cartesian × folds).
    3. Rank by mean IS E[R], cross-fold stability, and neighbor score.
    4. Evaluate OOS on each fold for the top IS candidates; aggregate trades.
    5. Optionally filter by ``n_OOS >= min``, ``E[R] > 0``, ``MDD <= max``,
       and OOS ``stability_frac >= 0.6``.

    ``feature_shift`` delays every derived input by that many bars, identically
    in-sample and out-of-sample. It exists for leakage validation; production
    runs leave it at 0.
    """
    if strategy not in SUPPORTED_WFO_STRATEGIES:
        raise ValueError(f"unsupported strategy for WFO: {strategy!r}")
    if top < 1:
        raise ValueError(f"top must be >= 1, got {top}")
    if stage_top < 1:
        raise ValueError(f"stage_top must be >= 1, got {stage_top}")
    shift = validate_feature_shift(feature_shift)

    active_grid = dict(grid) if grid is not None else _default_grid(strategy)
    windows = iter_anchored_windows(len(df), n_folds=n_folds, train_frac=wf_split)
    bt_kwargs = _bt_kwargs(
        strategy=strategy,
        use_regime_filter=use_regime_filter,
        initial_balance=initial_balance,
        fee_pct=fee_pct,
        slippage_pct=slippage_pct,
        risk_per_trade_pct=risk_per_trade_pct,
        feature_shift=shift,
    )
    eval_kwargs = {
        "strategy": strategy,
        "grid": active_grid,
        "n_jobs": n_jobs,
        "use_regime_filter": use_regime_filter,
        "initial_balance": initial_balance,
        "fee_pct": fee_pct,
        "slippage_pct": slippage_pct,
        "risk_per_trade_pct": risk_per_trade_pct,
        "feature_shift": shift,
    }

    print(
        f"=== WFO Anchored Windows (n_folds={len(windows)}, "
        f"wf_split={wf_split}, bars={len(df)}, stage_top={stage_top}) ==="
    )
    for w in windows:
        print(
            f"  fold={w.fold}: train=[{w.train_start}:{w.train_end}) "
            f"test=[{w.test_start}:{w.test_end})"
        )

    # Per-fold IS maps keyed by fingerprint for stable cross-fold joins.
    fold_metrics_by_fp: list[dict[str, tuple[AnyParamSet, WindowMetrics]]] = []
    params_by_fp: dict[str, AnyParamSet] = {}

    # Fold 0: full grid.
    w0 = windows[0]
    df_train0 = df.iloc[w0.train_start : w0.train_end].reset_index(drop=True)
    print(f"--- IS grid fold=0 (full) train_bars={len(df_train0)} ---")
    is_results0 = evaluate_grid_on_train(df_train0, active_grid, **{
        k: v for k, v in eval_kwargs.items() if k != "grid"
    })
    fold_map0: dict[str, tuple[AnyParamSet, WindowMetrics]] = {}
    for params, metrics in is_results0:
        fp = params.fingerprint()
        fold_map0[fp] = (params, metrics)
        params_by_fp[fp] = params
    fold_metrics_by_fp.append(fold_map0)

    # Shortlist for later folds from fold-0 ranking.
    fold0_ranked = rank_in_sample(
        is_results0,
        grid=active_grid,
        strategy=strategy,
        min_trades=min_trades,
    )
    keep_n = min(stage_top, len(fold0_ranked)) if fold0_ranked else 0
    if keep_n == 0 and is_results0:
        # Nothing passed min_trades — keep best by trade count for diagnostics.
        keep_n = min(stage_top, len(is_results0))
        staged_params = [
            p
            for p, _ in sorted(
                is_results0, key=lambda item: (-item[1].n_trades, item[0].fingerprint())
            )[:keep_n]
        ]
    else:
        staged_params = [p for p, _, _ in fold0_ranked[:keep_n]]
    print(f"--- Staging: carry {len(staged_params)} params into folds 1..{len(windows)-1} ---")

    for w in windows[1:]:
        df_train = df.iloc[w.train_start : w.train_end].reset_index(drop=True)
        print(
            f"--- IS grid fold={w.fold} (staged n={len(staged_params)}) "
            f"train_bars={len(df_train)} ---"
        )
        is_results = evaluate_params_on_train(df_train, staged_params, **eval_kwargs)
        fold_map: dict[str, tuple[AnyParamSet, WindowMetrics]] = {}
        for params, metrics in is_results:
            fp = params.fingerprint()
            fold_map[fp] = (params, metrics)
            params_by_fp[fp] = params
        fold_metrics_by_fp.append(fold_map)

    # Aggregate IS metrics + stability across folds (staged params only when multi-fold).
    tracked_fps = (
        {p.fingerprint() for p in staged_params}
        if len(windows) > 1
        else set(params_by_fp)
    )
    aggregated_is: list[tuple[AnyParamSet, WindowMetrics]] = []
    stability_map: dict[AnyParamSet, float] = {}
    er_map: dict[AnyParamSet, float] = {}
    for fp in tracked_fps:
        if fp not in params_by_fp:
            continue
        params = params_by_fp[fp]
        fold_ms: list[WindowMetrics] = []
        fold_ers: list[float] = []
        for fold_map in fold_metrics_by_fp:
            if fp not in fold_map:
                continue
            _, m = fold_map[fp]
            fold_ms.append(m)
            if m.n_trades >= min_trades:
                fold_ers.append(m.expectancy_r)
        agg = aggregate_window_metrics(fold_ms)
        aggregated_is.append((params, agg))
        stab = parameter_stability_score(fold_ers)
        stability_map[params] = stab
        er_map[params] = agg.expectancy_r

    nscore_map = {
        p: neighbor_score(p, er_map, grid=active_grid, strategy=strategy)
        for p, _ in aggregated_is
    }
    ranked = rank_in_sample(
        aggregated_is,
        train_er_by_params=er_map,
        neighbor_scores=nscore_map,
        stability_scores=stability_map,
        grid=active_grid,
        strategy=strategy,
        min_trades=min_trades,
    )

    eval_n = oos_eval_top if oos_eval_top is not None else max(top * 5, top)
    eval_n = min(eval_n, len(ranked))
    shortlist = ranked[:eval_n]

    # Precompute OOS regime masks once per fold.
    oos_mask_by_fold: list[dict[tuple[float, float], pd.Series] | None] = []
    for w in windows:
        df_test = df.iloc[w.test_start : w.test_end].reset_index(drop=True)
        if strategy == "donchian_atr" and use_regime_filter:
            oos_mask_by_fold.append(
                _donchian_regime_mask_cache(df_test, active_grid, feature_shift=shift)
            )
        else:
            oos_mask_by_fold.append(None)

    # OOS evaluation across all folds for shortlisted params.
    candidates: list[WfoCandidate] = []
    for params, train_metrics, nscore in shortlist:
        oos_r: list[float] = []
        oos_pnl: list[float] = []
        equity: list[float] = [initial_balance]
        fold_oos_metrics: list[WindowMetrics] = []

        for fold_i, w in enumerate(windows):
            df_test = df.iloc[w.test_start : w.test_end].reset_index(drop=True)
            oos_mask = _regime_mask_for_params(params, oos_mask_by_fold[fold_i])
            oos = run_atr_backtest(df_test, params, regime_mask=oos_mask, **bt_kwargs)
            fold_oos_metrics.append(_metrics_from_result(oos))
            for tr in oos.trade_records:
                oos_r.append(float(tr.r_multiple))
                oos_pnl.append(float(tr.pnl))
            if oos.equity_curve:
                start_eq = equity[-1]
                base = oos.equity_curve[0] if oos.equity_curve[0] else initial_balance
                scale = start_eq / base if base else 1.0
                for eq in oos.equity_curve[1:]:
                    equity.append(float(eq) * scale)

        test_metrics = _metrics_from_trade_lists(oos_r, oos_pnl, equity)
        if fold_oos_metrics:
            fold_mdd = max(m.max_drawdown_pct for m in fold_oos_metrics)
            if fold_mdd > test_metrics.max_drawdown_pct:
                test_metrics = replace(test_metrics, max_drawdown_pct=fold_mdd)

        ratio, oflag = overfit_flag(train_metrics.expectancy_r, test_metrics.expectancy_r)
        eff = wfo_efficiency_ratio(train_metrics.expectancy_r, test_metrics.expectancy_r)
        stab_frac = oos_stability_frac(fold_oos_metrics)
        robust = passes_oos_robustness(
            test_metrics,
            min_oos_trades=min_oos_trades,
            max_oos_dd_pct=max_oos_dd_pct,
            stability_frac=stab_frac,
        )
        if oflag == FLAG_OVERFIT:
            flag = FLAG_OVERFIT
        elif robust:
            flag = FLAG_ROBUST
        else:
            flag = FLAG_REJECTED

        candidates.append(
            WfoCandidate(
                params=params,
                train=train_metrics,
                neighbor_score=nscore,
                test=test_metrics,
                overfit_ratio=ratio,
                flag=flag,
                stability_score=float(stability_map.get(params, 0.0)),
                stability_frac=stab_frac,
                wfo_efficiency=eff,
                fold_oos=fold_oos_metrics,
            )
        )

    if apply_robustness_filter:
        robust_only = [c for c in candidates if c.flag == FLAG_ROBUST]
        pool = robust_only if robust_only else candidates
    else:
        pool = candidates

    def _final_key(c: WfoCandidate) -> tuple[float, float, float, float, str]:
        oos_er = c.test.expectancy_r if c.test is not None else float("-inf")
        return (
            -oos_er,
            -c.stability_frac,
            -c.stability_score,
            -c.neighbor_score,
            c.params.fingerprint(),
        )

    pool.sort(key=_final_key)
    return pool[:top]


def _fmt_pf(value: float) -> str:
    if math.isinf(value):
        return "inf"
    return f"{value:.4f}"


def _fmt_ratio(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    return f"{value:.4f}"


def _format_params(params: AnyParamSet) -> str:
    if isinstance(params, DonchianAtrParamSet):
        trail_s = (
            "n/a"
            if params.exit_mode == "fixed_rr"
            else f"{params.atr_mult_trail:g}"
        )
        return (
            f"dc={params.donchian_period} atr={params.atr_period} "
            f"sl={params.atr_mult_sl:g} rr={params.rr:g} side={params.side} "
            f"adx={params.adx_threshold:g} vol={params.vol_percentile_min:g} "
            f"exit={params.exit_mode} trail={trail_s}"
        )
    return (
        f"tp={params.tp_atr_mult:g} sl={params.sl_atr_mult:g} "
        f"ema={params.ema_fast}/{params.ema_slow} "
        f"rsi={params.rsi_period}@{params.rsi_entry_threshold:g}"
    )


def format_wfo_report(
    candidates: Sequence[WfoCandidate],
    *,
    symbol: str,
    timeframe: str,
    days: int,
    wf_split: float,
    n_folds: int = DEFAULT_N_FOLDS,
) -> str:
    """Plain-text report: top IS params with aggregated OOS metrics."""
    lines: list[str] = [
        f"Walk-Forward Optimization — {symbol} {timeframe} ({days}d, "
        f"wf_split={wf_split}, n_folds={n_folds})",
        f"Anchored expanding IS; OOS aggregated across {n_folds} fold(s)",
        f"Primary objective: maximize IS E_R subject to n_trades >= {MIN_TRAIN_TRADES}",
        f"OOS robustness: n>={MIN_OOS_TRADES}, E[R]>0, MDD<={MAX_OOS_DRAWDOWN_PCT:g}%, "
        f"stability_frac>={MIN_STABILITY_FRAC:g}",
        "",
    ]
    if not candidates:
        lines.append("No candidates passed the in-sample / robustness filters.")
        return "\n".join(lines)

    lines.append(
        f"{'#':<3} {'params':<72} {'IS_ER':>7} {'IS_n':>5} {'stab':>5} {'nbr':>5} "
        f"{'OOS_WR':>7} {'OOS_ER':>7} {'OOS_DD':>7} {'OOS_PF':>7} {'OOS_n':>5} "
        f"{'eff':>7} {'ratio':>7}  flag"
    )
    lines.append("-" * 170)

    for i, c in enumerate(candidates, start=1):
        params_s = _format_params(c.params)
        test = c.test
        if test is None:
            oos_wr = oos_er = oos_dd = oos_pf = oos_n = "n/a"
        else:
            oos_wr = f"{test.win_rate:.4f}"
            oos_er = f"{test.expectancy_r:.4f}"
            oos_dd = f"{test.max_drawdown_pct:.4f}"
            oos_pf = _fmt_pf(test.profit_factor)
            oos_n = str(test.n_trades)
        lines.append(
            f"{i:<3} {params_s:<72} {c.train.expectancy_r:7.4f} {c.train.n_trades:5d} "
            f"{c.stability_score:5.2f} {c.neighbor_score:5.2f} "
            f"{oos_wr:>7} {oos_er:>7} {oos_dd:>7} {oos_pf:>7} {oos_n:>5} "
            f"{_fmt_ratio(c.wfo_efficiency):>7} {_fmt_ratio(c.overfit_ratio):>7}  {c.flag}"
        )

    lines.append("")
    lines.append(
        f"Overfit rule: flag if E_R(test) < {OVERFIT_RATIO_THRESHOLD:g} × E_R(train) "
        "(or E_R(train) <= 0)."
    )

    summary = summarize_exit_modes(candidates)
    if not summary.empty:
        lines.append("")
        lines.append("Exit-mode summary (OOS candidates):")
        lines.append(summary.to_string(index=False))

    return "\n".join(lines)


def summarize_exit_modes(candidates: Sequence[WfoCandidate]) -> pd.DataFrame:
    """
    Group WFO candidates by exit_mode and report WR, E_R, MDD, trades, PF, efficiency.

    Uses OOS (test) metrics when available; falls back to IS train metrics.
    Non-Donchian candidates without ``exit_mode`` are labeled ``fixed_rr``.
    """
    rows: list[dict[str, Any]] = []
    for c in candidates:
        if isinstance(c.params, DonchianAtrParamSet):
            mode = str(c.params.exit_mode)
        else:
            mode = "fixed_rr"
        metrics = c.test if c.test is not None else c.train
        rows.append(
            {
                "exit_mode": mode,
                "win_rate": float(metrics.win_rate),
                "expectancy_r": float(metrics.expectancy_r),
                "max_drawdown_pct": float(metrics.max_drawdown_pct),
                "total_trades": int(metrics.n_trades),
                "profit_factor": float(metrics.profit_factor)
                if math.isfinite(metrics.profit_factor)
                else float("nan"),
                "wfo_efficiency": float(c.wfo_efficiency)
                if not math.isnan(c.wfo_efficiency)
                else float("nan"),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "exit_mode",
                "n_candidates",
                "win_rate",
                "expectancy_r",
                "max_drawdown_pct",
                "total_trades",
                "profit_factor",
                "wfo_efficiency",
                "best_expectancy_r",
            ]
        )

    df = pd.DataFrame(rows)
    grouped = (
        df.groupby("exit_mode", sort=True)
        .agg(
            n_candidates=("win_rate", "count"),
            win_rate=("win_rate", "mean"),
            expectancy_r=("expectancy_r", "mean"),
            max_drawdown_pct=("max_drawdown_pct", "mean"),
            total_trades=("total_trades", "sum"),
            profit_factor=("profit_factor", "mean"),
            wfo_efficiency=("wfo_efficiency", "mean"),
            best_expectancy_r=("expectancy_r", "max"),
        )
        .reset_index()
    )
    return grouped


def _candidate_to_row(c: WfoCandidate, rank: int) -> dict[str, Any]:
    params = c.params
    row: dict[str, Any] = {
        "rank": rank,
        "flag": c.flag,
        "architecture": c.architecture,
        "neighbor_score": c.neighbor_score,
        "stability_score": c.stability_score,
        "stability_frac": c.stability_frac,
        "wfo_efficiency": c.wfo_efficiency,
        "overfit_ratio": c.overfit_ratio,
        "is_n_trades": c.train.n_trades,
        "is_win_rate": c.train.win_rate,
        "is_expectancy_r": c.train.expectancy_r,
        "is_max_drawdown_pct": c.train.max_drawdown_pct,
        "is_profit_factor": c.train.profit_factor,
    }
    if isinstance(params, DonchianAtrParamSet):
        row.update(
            {
                "strategy": "donchian_atr",
                "donchian_period": params.donchian_period,
                "atr_period": params.atr_period,
                "atr_mult_sl": params.atr_mult_sl,
                "rr": params.rr,
                "side": params.side,
                "adx_threshold": params.adx_threshold,
                "vol_percentile_min": params.vol_percentile_min,
                "exit_mode": params.exit_mode,
                "atr_mult_trail": (
                    None if params.exit_mode == "fixed_rr" else params.atr_mult_trail
                ),
            }
        )
    else:
        row.update(
            {
                "strategy": "ema_rsi",
                "tp_atr_mult": params.tp_atr_mult,
                "sl_atr_mult": params.sl_atr_mult,
                "ema_fast": params.ema_fast,
                "ema_slow": params.ema_slow,
                "rsi_period": params.rsi_period,
                "rsi_entry_threshold": params.rsi_entry_threshold,
                "exit_mode": "fixed_rr",
            }
        )
    if c.test is not None:
        row.update(
            {
                "oos_n_trades": c.test.n_trades,
                "oos_win_rate": c.test.win_rate,
                "oos_expectancy_r": c.test.expectancy_r,
                "oos_max_drawdown_pct": c.test.max_drawdown_pct,
                "oos_profit_factor": c.test.profit_factor,
            }
        )
    return row


def export_wfo_candidates(
    candidates: Sequence[WfoCandidate],
    *,
    output_dir: str | Path = "reports",
    stem: str = "wfo_top_candidates",
) -> tuple[Path, Path]:
    """Export top candidates to JSON + CSV under ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [_candidate_to_row(c, i) for i, c in enumerate(candidates, start=1)]

    json_path = out / f"{stem}.json"
    csv_path = out / f"{stem}.csv"

    def _jsonable(v: Any) -> Any:
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return str(v)
        return v

    payload = [{k: _jsonable(v) for k, v in row.items()} for row in rows]
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: _jsonable(v) for k, v in row.items()})
    else:
        csv_path.write_text("", encoding="utf-8")

    return json_path, csv_path


def export_wfo_artifacts(
    candidates: Sequence[WfoCandidate],
    out_dir: str | Path = "reports",
    *,
    stem: str = "wfo_top10",
) -> tuple[Path, Path]:
    """Plan-facing export helper → ``wfo_top10.json`` / ``wfo_top10.csv``."""
    return export_wfo_candidates(candidates, output_dir=out_dir, stem=stem)


def format_comparative_report(summary: pd.DataFrame) -> str:
    """Plain-text baseline vs enhanced architecture comparison table."""
    lines = [
        "=== Architecture Comparison (best OOS candidate per family) ===",
        "Arms: (a) baseline no-regime fixed_rr | (b) regime fixed_rr | "
        "(c) regime chandelier | (d) regime partial_tp",
        "",
    ]
    if summary.empty:
        lines.append("No architecture results available.")
    else:
        lines.append(summary.to_string(index=False))
    return "\n".join(lines)


def compare_architectures(
    df: pd.DataFrame,
    *,
    wf_split: float = DEFAULT_WF_SPLIT,
    n_folds: int = DEFAULT_N_FOLDS,
    top: int = 5,
    n_jobs: int = 1,
    stage_top: int = DEFAULT_STAGE_TOP,
    min_trades: int = MIN_TRAIN_TRADES,
    min_oos_trades: int = MIN_OOS_TRADES,
    max_oos_dd_pct: float = MAX_OOS_DRAWDOWN_PCT,
    initial_balance: float = 10_000.0,
    fee_pct: float = 0.00075,
    slippage_pct: float = 0.0005,
    risk_per_trade_pct: float = 1.0,
    feature_shift: int = NO_SHIFT,
    architectures: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[WfoCandidate]]]:
    """
    Compare baseline vs enhanced Donchian architectures under identical WFO folds.

    ``architectures`` restricts the run to a subset of ``ARCHITECTURE_LABELS``
    keys (default: all four arms, in canonical a→d order). ``feature_shift``
    delays every derived input — leakage validation only.

    Returns a summary DataFrame and the per-architecture candidate lists.
    """
    base_grid = dict(DONCHIAN_ATR_WFO_GRID)
    all_scenarios: list[tuple[str, bool, list[str]]] = [
        ("baseline_no_regime_fixed_rr", False, ["fixed_rr"]),
        ("regime_fixed_rr", True, ["fixed_rr"]),
        ("regime_chandelier", True, ["chandelier"]),
        ("regime_partial_tp", True, ["partial_tp"]),
    ]
    if architectures is None:
        scenarios = all_scenarios
    else:
        wanted = list(architectures)
        unknown = [a for a in wanted if a not in ARCHITECTURE_LABELS]
        if unknown:
            raise ValueError(
                f"unknown architecture keys: {unknown}; "
                f"expected any of {sorted(ARCHITECTURE_LABELS)}"
            )
        scenarios = [s for s in all_scenarios if s[0] in set(wanted)]

    by_arch: dict[str, list[WfoCandidate]] = {}
    summary_rows: list[dict[str, Any]] = []

    for arch_key, use_regime, modes in scenarios:
        grid = dict(base_grid)
        grid["exit_mode"] = list(modes)
        print(f"\n######## Architecture: {ARCHITECTURE_LABELS[arch_key]} ########")
        cands = walk_forward_optimize(
            df,
            strategy="donchian_atr",
            wf_split=wf_split,
            n_folds=n_folds,
            top=top,
            grid=grid,
            n_jobs=n_jobs,
            stage_top=stage_top,
            use_regime_filter=use_regime,
            min_trades=min_trades,
            min_oos_trades=min_oos_trades,
            max_oos_dd_pct=max_oos_dd_pct,
            apply_robustness_filter=True,
            initial_balance=initial_balance,
            fee_pct=fee_pct,
            slippage_pct=slippage_pct,
            risk_per_trade_pct=risk_per_trade_pct,
            feature_shift=feature_shift,
        )
        for c in cands:
            c.architecture = arch_key
        by_arch[arch_key] = cands

        if not cands:
            summary_rows.append(
                {
                    "architecture_key": arch_key,
                    "arm": ARCHITECTURE_ARM_LETTER[arch_key],
                    "architecture": ARCHITECTURE_LABELS[arch_key],
                    "n_candidates": 0,
                    "win_rate": float("nan"),
                    "expectancy_r": float("nan"),
                    "max_drawdown_pct": float("nan"),
                    "total_trades": 0,
                    "profit_factor": float("nan"),
                    "wfo_efficiency": float("nan"),
                    "stability_frac": float("nan"),
                    "flag": FLAG_REJECTED,
                    "gate_pass": False,
                    "er_mdd_ratio": float("nan"),
                }
            )
            continue

        best = cands[0]
        m = best.test if best.test is not None else best.train
        er = float(m.expectancy_r)
        mdd = float(m.max_drawdown_pct)
        er_mdd = (er / mdd) if mdd > 0.0 and math.isfinite(mdd) else float("nan")
        summary_rows.append(
            {
                "architecture_key": arch_key,
                "arm": ARCHITECTURE_ARM_LETTER[arch_key],
                "architecture": ARCHITECTURE_LABELS[arch_key],
                "n_candidates": len(cands),
                "win_rate": float(m.win_rate),
                "expectancy_r": er,
                "max_drawdown_pct": mdd,
                "total_trades": int(m.n_trades),
                "profit_factor": float(m.profit_factor)
                if math.isfinite(m.profit_factor)
                else float("nan"),
                "wfo_efficiency": float(best.wfo_efficiency)
                if not math.isnan(best.wfo_efficiency)
                else float("nan"),
                "stability_frac": float(best.stability_frac),
                "flag": best.flag,
                "gate_pass": best.flag == FLAG_ROBUST,
                "er_mdd_ratio": er_mdd,
            }
        )

    return pd.DataFrame(summary_rows), by_arch
