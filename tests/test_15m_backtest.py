"""Mechanics of the 15m backtest, metrics, gate, and walk-forward construction.

These are the tests that pin the numbers a report would quote. The causality
tests in ``tests/test_15m_causality.py`` establish that a signal is computable
from the past; these establish that a signal, once given, is *executed and priced*
the way the report claims — filled at the next bar's open, charged fee and
slippage on both legs, and gated on unmodified thresholds.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from architectures_15m import BARS_PER_DAY
from architectures_15m.backtest import (
    DEFAULT_INITIAL_EQUITY,
    DEFAULT_RISK_PER_TRADE_FRAC,
    REASON_INITIAL_STOP,
    REASON_NAMES,
    REASON_TIME_STOP,
    REASON_TRAIL_STOP,
    simulate,
    warmup_numba_15m,
)
from architectures_15m.costs import DEFAULT_COSTS, CostModel15m
from architectures_15m.features import compute_features
from architectures_15m.metrics import (
    EMPTY_METRICS,
    combine_metrics,
    compute_metrics,
    wfo_efficiency,
)
from architectures_15m.params import (
    EXIT_PARTIAL_TP,
    EXIT_TRAIL,
    SESSION_ALL,
    ParamSet15m,
    grid_size,
    iter_param_sets,
    max_warmup_bars,
)
from architectures_15m.thresholds import GATE
from architectures_15m.wfo import (
    apply_gate,
    evaluate_fixed_params,
    iter_anchored_windows,
    walk_forward_optimize_15m,
)
from tests.helpers_15m import close_times, make_15m_ohlcv


@pytest.fixture(scope="module", autouse=True)
def _warm() -> None:
    """Compile the kernels once so a JIT cost is not attributed to a test."""
    warmup_numba_15m()


def _param(**overrides: object) -> ParamSet15m:
    base = {
        "breakout_lookback": 16,
        "atr_lookback": 48,
        "trend_ema_bars": 192,
        "trend_slope_bars": 96,
        "vol_rank_window": 2_880,
        "vol_rank_min": 0.30,
        "vol_rank_max": 1.00,
        "atr_mult_sl": 3.0,
        "atr_mult_trail": 3.0,
        "max_hold_bars": 96,
        "exit_mode": EXIT_TRAIL,
        "cost_hurdle_mult": 3.0,
        "regime_confirm_bars": 1,
        "session_filter": SESSION_ALL,
    }
    base.update(overrides)
    return ParamSet15m(**base)  # type: ignore[arg-type]


def _hand_frame(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
) -> pd.DataFrame:
    """A tiny frame with hand-chosen bars, for exact arithmetic assertions."""
    n = len(opens)
    return pd.DataFrame(
        {
            "timestamp": close_times(n),
            "open": np.array(opens, dtype=np.float64),
            "high": np.array(highs, dtype=np.float64),
            "low": np.array(lows, dtype=np.float64),
            "close": np.array(closes, dtype=np.float64),
            "volume": np.full(n, 10.0),
        }
    )


class _FlatBundle:
    """Minimal stand-in for a feature bundle, with a constant ATR.

    The backtest kernel reads only ``atr`` and ``atr_pct`` from the bundle, so a
    hand-built stub lets a test choose the exact risk unit and therefore assert on
    exact fill and stop prices instead of approximations.
    """

    def __init__(self, n: int, atr: float, price: float) -> None:
        self.atr = np.full(n, atr, dtype=np.float64)
        self.atr_pct = np.full(n, atr / price, dtype=np.float64)

    def __len__(self) -> int:
        return int(self.atr.shape[0])


# ---------------------------------------------------------------------------
# Execution mechanics
# ---------------------------------------------------------------------------


def test_entry_fills_at_next_bar_open_with_slippage() -> None:
    """A signal at ``t`` must fill at ``open[t+1]``, worsened by slippage.

    Filling at ``close[t]`` — the price that produced the signal — is the single
    most common way a backtest becomes unreproducible, so this is asserted on
    exact arithmetic rather than inferred from aggregate metrics.
    """
    frame = _hand_frame(
        opens=[100.0, 101.0, 101.0, 101.0],
        highs=[100.5, 101.5, 101.5, 101.5],
        lows=[99.5, 100.5, 100.5, 100.5],
        closes=[100.0, 101.0, 101.0, 101.0],
    )
    atr = 1.0
    bundle = _FlatBundle(len(frame), atr, 100.0)
    params = _param(atr_mult_sl=2.0, max_hold_bars=1)
    entries = np.array([True, False, False, False])

    costs = CostModel15m(fee_pct=0.0, base_slippage_pct=0.001, slippage_atr_frac=0.0)
    ledger = simulate(frame, bundle, params, entries, costs)  # type: ignore[arg-type]

    assert ledger.n_trades == 1
    assert int(ledger.entry_idx[0]) == 1, "fill bar must be the bar after the signal"

    expected_fill = 101.0 * 1.001
    expected_risk = params.atr_mult_sl * atr
    qty = (DEFAULT_INITIAL_EQUITY * DEFAULT_RISK_PER_TRADE_FRAC) / expected_risk

    # Time stop after one bar: exits at close[2] worsened by slippage.
    expected_exit = 101.0 * 0.999
    expected_pnl = qty * (expected_exit - expected_fill)
    assert float(ledger.pnl[0]) == pytest.approx(expected_pnl, rel=1e-9)
    assert float(ledger.r[0]) == pytest.approx(expected_pnl / (qty * expected_risk), rel=1e-9)
    assert REASON_NAMES[int(ledger.reason[0])] == REASON_NAMES[REASON_TIME_STOP]


def test_no_trade_is_opened_on_the_final_bar() -> None:
    """There is no ``t+1`` to fill against, so the entry must be dropped."""
    frame = _hand_frame([100.0] * 3, [101.0] * 3, [99.0] * 3, [100.0] * 3)
    bundle = _FlatBundle(3, 1.0, 100.0)
    entries = np.array([False, False, True])
    ledger = simulate(frame, bundle, _param(), entries, DEFAULT_COSTS)  # type: ignore[arg-type]
    assert ledger.n_trades == 0


def test_stop_is_taken_before_target_within_one_bar() -> None:
    """When a bar spans both levels the pessimistic outcome is recorded.

    An intrabar sequence is unknowable from OHLC. Assuming the favourable order is
    how a backtest manufactures an edge that does not exist, so the kernel must
    always resolve the ambiguity against the trade.
    """
    frame = _hand_frame(
        opens=[100.0, 100.0, 100.0],
        highs=[100.0, 110.0, 100.0],  # bar 1 hits the 1R target...
        lows=[100.0, 90.0, 100.0],  # ...and the stop
        closes=[100.0, 100.0, 100.0],
    )
    bundle = _FlatBundle(3, 1.0, 100.0)
    params = _param(exit_mode=EXIT_PARTIAL_TP, atr_mult_sl=2.0)
    entries = np.array([True, False, False])
    costs = CostModel15m(fee_pct=0.0, base_slippage_pct=0.0, slippage_atr_frac=0.0)

    ledger = simulate(frame, bundle, params, entries, costs)  # type: ignore[arg-type]
    assert ledger.n_trades == 1
    assert int(ledger.reason[0]) == REASON_INITIAL_STOP
    assert float(ledger.r[0]) < 0.0
    assert not bool(ledger.partial[0]), "the partial must not be credited on a stop bar"


def test_time_stop_closes_the_trade_at_max_hold() -> None:
    n = 40
    frame = _hand_frame([100.0] * n, [100.2] * n, [99.8] * n, [100.0] * n)
    bundle = _FlatBundle(n, 1.0, 100.0)
    params = _param(max_hold_bars=10, atr_mult_sl=5.0)
    entries = np.zeros(n, dtype=bool)
    entries[0] = True
    ledger = simulate(frame, bundle, params, entries, DEFAULT_COSTS)  # type: ignore[arg-type]
    assert ledger.n_trades == 1
    assert int(ledger.reason[0]) == REASON_TIME_STOP
    assert int(ledger.bars[0]) == 10


def test_trail_ratchets_and_reports_a_trail_stop() -> None:
    """A run-up then reversal must exit on the ratcheted stop, not the initial one."""
    opens = [100.0, 100.0, 110.0, 120.0, 120.0]
    highs = [100.0, 101.0, 121.0, 121.0, 121.0]
    lows = [100.0, 99.0, 109.0, 119.0, 100.0]
    closes = [100.0, 100.0, 120.0, 120.0, 100.0]
    frame = _hand_frame(opens, highs, lows, closes)
    bundle = _FlatBundle(len(frame), 1.0, 100.0)
    params = _param(atr_mult_sl=5.0, atr_mult_trail=1.0, max_hold_bars=96)
    entries = np.array([True, False, False, False, False])
    costs = CostModel15m(fee_pct=0.0, base_slippage_pct=0.0, slippage_atr_frac=0.0)

    ledger = simulate(frame, bundle, params, entries, costs)  # type: ignore[arg-type]
    assert ledger.n_trades == 1
    assert int(ledger.reason[0]) == REASON_TRAIL_STOP
    assert float(ledger.r[0]) > 0.0, "a 20-point run-up trailed by 1 ATR must be a win"


def test_partial_tp_mode_books_a_scale_out() -> None:
    """``m15_partial_tp`` must actually differ from ``m15_trail`` on the same bars."""
    opens = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    highs = [100.0, 100.5, 103.0, 103.0, 100.5, 100.5]
    lows = [100.0, 99.8, 99.9, 99.9, 99.0, 90.0]
    closes = [100.0, 100.0, 102.5, 102.0, 100.0, 95.0]
    frame = _hand_frame(opens, highs, lows, closes)
    bundle = _FlatBundle(len(frame), 1.0, 100.0)
    entries = np.array([True, False, False, False, False, False])
    costs = CostModel15m(fee_pct=0.0, base_slippage_pct=0.0, slippage_atr_frac=0.0)

    trail = simulate(
        frame, bundle, _param(exit_mode=EXIT_TRAIL, atr_mult_sl=2.0), entries, costs  # type: ignore[arg-type]
    )
    partial = simulate(
        frame,
        bundle,  # type: ignore[arg-type]
        _param(exit_mode=EXIT_PARTIAL_TP, atr_mult_sl=2.0),
        entries,
        costs,
    )
    assert partial.n_trades == trail.n_trades == 1
    assert bool(partial.partial[0]), "1R was exceeded; the scale-out should have filled"
    assert not bool(trail.partial[0])
    assert float(partial.r[0]) != float(trail.r[0])


def test_costs_are_charged_on_both_legs() -> None:
    """A zero-move round trip must lose exactly the modelled round-trip cost."""
    n = 12
    frame = _hand_frame([100.0] * n, [100.0] * n, [100.0] * n, [100.0] * n)
    bundle = _FlatBundle(n, 1.0, 100.0)
    params = _param(atr_mult_sl=10.0, max_hold_bars=1)
    entries = np.zeros(n, dtype=bool)
    entries[0] = True

    costs = CostModel15m(fee_pct=0.001, base_slippage_pct=0.002, slippage_atr_frac=0.0)
    ledger = simulate(frame, bundle, params, entries, costs)  # type: ignore[arg-type]
    assert ledger.n_trades == 1

    fill = 100.0 * 1.002
    exit_price = 100.0 * 0.998
    qty = (DEFAULT_INITIAL_EQUITY * DEFAULT_RISK_PER_TRADE_FRAC) / (10.0 * 1.0)
    expected = qty * (exit_price - fill) - fill * qty * 0.001 - exit_price * qty * 0.001
    assert float(ledger.pnl[0]) == pytest.approx(expected, rel=1e-9)
    assert float(ledger.pnl[0]) < 0.0


def test_slippage_multiplier_monotonically_worsens_results() -> None:
    frame = make_15m_ohlcv(5_000, seed=3, trend=0.00005)
    params = _param()
    bundle = compute_features(frame, params.feature_key)
    from architectures_15m.features import entry_mask

    entries = entry_mask(frame, bundle, params, DEFAULT_COSTS)
    if entries.sum() < 5:
        pytest.skip("synthetic frame produced too few entries to compare")

    previous = math.inf
    for multiplier in (1.0, 2.0, 3.0):
        ledger = simulate(
            frame, bundle, params, entries, DEFAULT_COSTS.with_multiplier(multiplier)
        )
        total = float(ledger.pnl.sum())
        assert total <= previous + 1e-9, (
            f"raising slippage to x{multiplier} improved total PnL"
        )
        previous = total


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


def test_cost_model_scales_with_volatility() -> None:
    costs = CostModel15m()
    quiet = costs.round_trip_cost_frac(0.001)
    busy = costs.round_trip_cost_frac(0.02)
    assert busy > quiet, "slippage must scale with the ATR present at the fill"
    assert quiet == pytest.approx(2.0 * (0.00075 + (0.0008 + 0.05 * 0.001)))


def test_cost_model_is_stricter_than_the_4h_model() -> None:
    """The 15m slippage floor must not be looser than the 4h one.

    The 4h engine charges a flat 5 bps of slippage per leg. A 15m fill lands in a
    thinner book, so the floor here is 8 bps; equal would be defensible, lower
    never is.
    """
    costs = CostModel15m()
    assert costs.base_slippage_pct >= 0.0005
    assert costs.slippage_atr_frac > 0.0
    assert costs.slippage_frac(0.0) >= 0.0005


def test_with_multiplier_touches_only_slippage() -> None:
    """The published fee schedule is a constant, not a sensitivity axis."""
    scaled = DEFAULT_COSTS.with_multiplier(3.0)
    assert scaled.slippage_multiplier == 3.0
    assert scaled.fee_pct == DEFAULT_COSTS.fee_pct
    assert scaled.base_slippage_pct == DEFAULT_COSTS.base_slippage_pct
    assert scaled.slippage_atr_frac == DEFAULT_COSTS.slippage_atr_frac
    assert scaled.slippage_frac(0.01) == pytest.approx(
        3.0 * DEFAULT_COSTS.slippage_frac(0.01)
    )


def test_negative_atr_pct_cannot_credit_negative_slippage() -> None:
    assert CostModel15m().slippage_frac(-1.0) >= 0.0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_empty_ledger_yields_empty_metrics() -> None:
    frame = _hand_frame([100.0] * 5, [100.0] * 5, [100.0] * 5, [100.0] * 5)
    bundle = _FlatBundle(5, 1.0, 100.0)
    ledger = simulate(
        frame, bundle, _param(), np.zeros(5, dtype=bool), DEFAULT_COSTS  # type: ignore[arg-type]
    )
    assert compute_metrics(ledger) == EMPTY_METRICS


def test_trades_per_day_uses_the_15m_bar_count() -> None:
    """96 bars per day, not 6 — the figure the "one trade per day" goal is read against."""
    assert BARS_PER_DAY == 96
    n = 4 * BARS_PER_DAY
    frame = _hand_frame([100.0] * n, [100.2] * n, [99.8] * n, [100.0] * n)
    bundle = _FlatBundle(n, 1.0, 100.0)
    params = _param(atr_mult_sl=20.0, max_hold_bars=1)
    entries = np.zeros(n, dtype=bool)
    entries[[0, 96, 192]] = True

    metrics = compute_metrics(simulate(frame, bundle, params, entries, DEFAULT_COSTS))  # type: ignore[arg-type]
    assert metrics.n_trades == 3
    assert metrics.trades_per_day == pytest.approx(3.0 / 4.0)


def test_combine_metrics_chains_folds_onto_one_curve() -> None:
    """Pooled drawdown must be measured on a continuous curve, not per fold."""
    n = 60
    frame = _hand_frame([100.0] * n, [100.2] * n, [99.8] * n, [100.0] * n)
    bundle = _FlatBundle(n, 1.0, 100.0)
    params = _param(atr_mult_sl=20.0, max_hold_bars=1)
    entries = np.zeros(n, dtype=bool)
    entries[[0, 10, 20]] = True
    ledger = simulate(frame, bundle, params, entries, DEFAULT_COSTS)  # type: ignore[arg-type]

    single = compute_metrics(ledger)
    pooled = combine_metrics([ledger, ledger])
    assert pooled.n_trades == 2 * single.n_trades
    assert pooled.expectancy_r == pytest.approx(single.expectancy_r)
    assert pooled.max_drawdown_pct >= single.max_drawdown_pct


def test_combine_metrics_ignores_empty_ledgers() -> None:
    assert combine_metrics([]) == EMPTY_METRICS


def test_wfo_efficiency_is_nan_when_in_sample_is_not_positive() -> None:
    assert math.isnan(wfo_efficiency(0.0, 0.5))
    assert math.isnan(wfo_efficiency(-0.1, 0.5))
    assert wfo_efficiency(0.5, 0.25) == pytest.approx(0.5)
    assert wfo_efficiency(0.25, 0.5) == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


def _metrics(**overrides: object):
    base = {
        "n_trades": 500,
        "expectancy_r": 0.10,
        "win_rate": 0.45,
        "profit_factor": 1.4,
        "max_drawdown_pct": 12.0,
        "total_return_pct": 40.0,
        "avg_bars_held": 30.0,
        "trades_per_day": 1.2,
        "gross_profit": 100.0,
        "gross_loss": 70.0,
        "partial_fill_rate": 0.3,
    }
    base.update(overrides)
    from architectures_15m.metrics import Metrics15m

    return Metrics15m(**base)  # type: ignore[arg-type]


def test_gate_passes_a_clean_candidate() -> None:
    passed, reasons = apply_gate(_metrics(), 0.8)
    assert passed and reasons == []


@pytest.mark.parametrize(
    "overrides,stability,needle",
    [
        ({"n_trades": 99}, 0.8, "OOS trades"),
        ({"expectancy_r": 0.0}, 0.8, "expectancy"),
        ({"expectancy_r": -0.01}, 0.8, "expectancy"),
        ({"max_drawdown_pct": 25.01}, 0.8, "drawdown"),
        ({}, 0.59, "stability"),
    ],
)
def test_gate_rejects_each_violation(
    overrides: dict[str, object], stability: float, needle: str
) -> None:
    passed, reasons = apply_gate(_metrics(**overrides), stability)
    assert not passed
    assert any(needle in reason for reason in reasons), reasons


def test_gate_trade_floor_is_the_stricter_of_the_two() -> None:
    """The 15m floor of 100 binds, not the inherited 4h floor of 30."""
    assert GATE.effective_min_oos_trades == 100
    assert not apply_gate(_metrics(n_trades=50), 0.9)[0]


def test_gate_reports_every_failure_not_just_the_first() -> None:
    passed, reasons = apply_gate(
        _metrics(n_trades=10, expectancy_r=-0.5, max_drawdown_pct=90.0), 0.1
    )
    assert not passed
    assert len(reasons) == 4, reasons


# ---------------------------------------------------------------------------
# Walk-forward construction
# ---------------------------------------------------------------------------


def test_anchored_windows_are_contiguous_and_non_overlapping() -> None:
    windows = iter_anchored_windows(100_000, n_folds=5, train_frac=0.6)
    assert len(windows) == 5
    assert windows[0].test_start == 60_000
    assert windows[-1].test_end == 100_000
    for window in windows:
        assert window.train_start == 0, "folds must be anchored, not rolling"
        assert window.train_end == window.test_start
        assert window.test_end > window.test_start
    for earlier, later in zip(windows, windows[1:], strict=True):
        assert later.test_start == earlier.test_end
        assert later.train_end > earlier.train_end, "training window must expand"


def test_no_training_window_ever_contains_a_test_bar() -> None:
    for window in iter_anchored_windows(70_000, n_folds=5, train_frac=0.6):
        assert window.train_end <= window.test_start


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_folds": 0},
        {"train_frac": 0.0},
        {"train_frac": 1.0},
    ],
)
def test_anchored_windows_reject_invalid_geometry(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        iter_anchored_windows(10_000, **kwargs)  # type: ignore[arg-type]


def test_anchored_windows_reject_a_frame_too_short_for_the_folds() -> None:
    with pytest.raises(ValueError):
        iter_anchored_windows(6, n_folds=5, train_frac=0.6)


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


def test_grid_is_deduplicated_and_the_expected_size() -> None:
    for exit_mode in (EXIT_TRAIL, EXIT_PARTIAL_TP):
        sets = list(iter_param_sets(exit_mode))
        assert len({params.fingerprint() for params in sets}) == len(sets)
        assert grid_size(exit_mode) == len(sets)
        assert all(params.exit_mode == exit_mode for params in sets)


def test_max_warmup_matches_the_grid() -> None:
    """The reported warm-up must cover the longest lookback in the grid."""
    warmup = max_warmup_bars()
    assert warmup >= 2_880
    for params in iter_param_sets(EXIT_TRAIL):
        assert params.vol_rank_window <= warmup
        assert params.trend_ema_bars + params.trend_slope_bars <= warmup + 96


def test_param_set_rejects_an_inverted_volatility_band() -> None:
    with pytest.raises(ValueError):
        _param(vol_rank_min=0.9, vol_rank_max=0.4)


def test_param_set_rejects_an_unknown_exit_mode() -> None:
    with pytest.raises(ValueError):
        _param(exit_mode="regime_chandelier")  # a 4h arm name


def test_param_set_rejects_short_side() -> None:
    """Spot, no borrow — a short would be unexecutable."""
    with pytest.raises(ValueError):
        _param(side="short")


# ---------------------------------------------------------------------------
# End-to-end smoke
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def wfo_frame() -> pd.DataFrame:
    return make_15m_ohlcv(12_000, seed=19, trend=0.00003)


def test_walk_forward_runs_end_to_end_on_a_trimmed_grid(wfo_frame: pd.DataFrame) -> None:
    """The pipeline must complete and never report a gate pass it did not earn.

    Runs on a deliberately tiny grid: the point is that plumbing works and that
    the reported fields are internally consistent, not that a synthetic random
    walk produces an edge. A pass here would be surprising and is not asserted.
    """
    grid = {
        "breakout_lookback": [16],
        "atr_lookback": [48],
        "trend_ema_bars": [192],
        "trend_slope_bars": [96],
        "vol_rank_window": [2_880],
        "vol_band": [(0.30, 1.00)],
        "atr_mult_sl": [2.0, 3.0],
        "atr_mult_trail": [3.0],
        "max_hold_bars": [96],
        "cost_hurdle_mult": [3.0],
        "regime_confirm_bars": [1],
        "session_filter": [SESSION_ALL],
    }
    run = walk_forward_optimize_15m(
        wfo_frame,
        EXIT_TRAIL,
        symbol="BTC/USDT",
        n_folds=3,
        train_frac=0.6,
        stage_top=4,
        grid=grid,
        top=3,
    )
    assert run.symbol == "BTC/USDT"
    payload = run.as_dict(top=3)
    assert payload["timeframe"] == "15m"

    if run.best is None:
        return
    candidate = run.best
    recomputed, reasons = apply_gate(candidate.test, candidate.stability_frac)
    assert candidate.gate_pass == recomputed
    assert list(candidate.gate_reasons) == reasons
    if candidate.gate_pass:
        assert candidate.test.n_trades >= GATE.effective_min_oos_trades
        assert candidate.test.expectancy_r > 0.0
        assert candidate.test.max_drawdown_pct <= GATE.max_oos_drawdown_pct
        assert candidate.stability_frac >= GATE.min_stability_frac


def test_evaluate_fixed_params_is_reproducible(wfo_frame: pd.DataFrame) -> None:
    """Two identical fixed-parameter evaluations must agree exactly.

    The cost sensitivity sweep and the fixed-parameter leakage probe both rely on
    this: if the evaluation were not deterministic, a difference between the base
    case and a multiplied case could not be attributed to the cost change.
    """
    params = _param()
    first = evaluate_fixed_params(
        wfo_frame, params, symbol="BTC/USDT", n_folds=3, train_frac=0.6
    )
    second = evaluate_fixed_params(
        wfo_frame, params, symbol="BTC/USDT", n_folds=3, train_frac=0.6
    )
    if first is None:
        assert second is None
        return
    assert second is not None
    assert first.test.n_trades == second.test.n_trades
    assert first.test.expectancy_r == pytest.approx(second.test.expectancy_r)
    assert first.stability_frac == pytest.approx(second.stability_frac)


def test_fixed_evaluation_respects_the_requested_cost_model(
    wfo_frame: pd.DataFrame,
) -> None:
    """Tripled slippage must not improve the outcome."""
    params = _param()
    base = evaluate_fixed_params(
        wfo_frame, params, symbol="BTC/USDT", n_folds=3, train_frac=0.6
    )
    if base is None or base.test.n_trades == 0:
        pytest.skip("no trades under the base cost model")
    worse = evaluate_fixed_params(
        wfo_frame,
        params,
        symbol="BTC/USDT",
        costs=DEFAULT_COSTS.with_multiplier(3.0),
        n_folds=3,
        train_frac=0.6,
    )
    if worse is None:
        return
    assert worse.test.expectancy_r <= base.test.expectancy_r + 1e-9
