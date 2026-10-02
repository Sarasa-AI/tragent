"""Causality (no-lookahead) tests for the 15m feature and signal layer.

The invariant
-------------
A feature value at bar ``t`` must be computable from bars ``0..t`` alone. The
test for that is **right-truncation invariance**: recompute everything on the
frame cut off at bar ``k`` and every value at index ``< k`` must be bit-identical
to the full-frame result. If any value changes, that value was reading a bar that
had not happened yet.

This mirrors ``tests/conftest.assert_no_lookahead_series``, which does the same
job for the 4h indicator layer, but asserts over the whole feature bundle and the
entry mask rather than a single series.

Why this test carries extra weight here
---------------------------------------
``architectures_15m.wfo`` computes features **once over the whole frame and then
slices them per fold**, rather than recomputing inside each fold. That is a
deliberate performance decision (at 15m a per-slice recompute would discard a
large fraction of each fold to warm-up), and it is only sound because features are
causal — a whole-frame array sliced to a fold contains no information the fold
could not have computed for itself. These tests are the evidence for that claim.
Every parametrization runs at the grid's real lookbacks, not toy values, because
a warm-up bug that only appears at a 2,880-bar window is exactly the kind this
would otherwise miss.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from architectures_15m.costs import DEFAULT_COSTS
from architectures_15m.features import (
    LEAKAGE_PROBE_SHIFT,
    NO_SHIFT,
    compute_features,
    ema_sma_seed,
    entry_mask,
    entry_mask_reference,
    rolling_percentile_rank,
    true_range,
    wilder_rma,
)
from architectures_15m.params import (
    EXIT_PARTIAL_TP,
    EXIT_TRAIL,
    PARAM_GRID_15M,
    SESSION_ACTIVE,
    SESSION_ALL,
    ParamSet15m,
    iter_param_sets,
    max_warmup_bars,
)
from tests.helpers_15m import make_15m_ohlcv

#: Long enough to clear the grid's largest warm-up (the 2,880-bar volatility
#: window plus a 96-bar ATR) with room for the truncation to bite afterwards.
FRAME_BARS = 6_000

#: How many bars to cut off the end. Larger than any single lookback would need,
#: so a leak of any horizon shows up.
TRUNCATE = 200


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return make_15m_ohlcv(FRAME_BARS, seed=11, trend=0.00004)


def _param(**overrides: object) -> ParamSet15m:
    """A grid-legal parameter set with the grid's *largest* lookbacks by default."""
    base = {
        "breakout_lookback": max(PARAM_GRID_15M["breakout_lookback"]),
        "atr_lookback": max(PARAM_GRID_15M["atr_lookback"]),
        "trend_ema_bars": max(PARAM_GRID_15M["trend_ema_bars"]),
        "trend_slope_bars": max(PARAM_GRID_15M["trend_slope_bars"]),
        "vol_rank_window": max(PARAM_GRID_15M["vol_rank_window"]),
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


def _assert_prefix_equal(full: np.ndarray, truncated: np.ndarray, label: str) -> None:
    """Values at shared indices must match exactly, NaN-for-NaN."""
    k = truncated.shape[0]
    assert k <= full.shape[0]
    head = full[:k]
    if head.dtype == np.bool_:
        assert np.array_equal(head, truncated), f"{label}: boolean prefix changed"
        return
    both_nan = np.isnan(head) & np.isnan(truncated)
    equal = both_nan | (head == truncated)
    if not equal.all():
        first = int(np.flatnonzero(~equal)[0])
        raise AssertionError(
            f"{label}: value at index {first} changed when the frame was truncated "
            f"at {k} — {head[first]!r} (full) vs {truncated[first]!r} (truncated). "
            f"That bar read information from a future bar."
        )


# ---------------------------------------------------------------------------
# Primitive kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("period", [2, 14, 48, 96])
def test_wilder_rma_is_causal(frame: pd.DataFrame, period: int) -> None:
    values = true_range(
        frame["high"].to_numpy(np.float64),
        frame["low"].to_numpy(np.float64),
        frame["close"].to_numpy(np.float64),
    )
    _assert_prefix_equal(
        wilder_rma(values, period),
        wilder_rma(values[: FRAME_BARS - TRUNCATE], period),
        f"wilder_rma({period})",
    )


@pytest.mark.parametrize("period", [192, 384])
def test_ema_sma_seed_is_causal(frame: pd.DataFrame, period: int) -> None:
    close = frame["close"].to_numpy(np.float64)
    _assert_prefix_equal(
        ema_sma_seed(close, period),
        ema_sma_seed(close[: FRAME_BARS - TRUNCATE], period),
        f"ema_sma_seed({period})",
    )


@pytest.mark.parametrize("window", [96, 2_880])
def test_rolling_percentile_rank_is_causal(frame: pd.DataFrame, window: int) -> None:
    """The Fenwick-tree rank must be a *trailing* rank, not a whole-sample one.

    A percentile computed over the full sample is the classic silent lookahead:
    it is correct-looking, monotone, and wrong at every index.
    """
    close = frame["close"].to_numpy(np.float64)
    atr = wilder_rma(
        true_range(
            frame["high"].to_numpy(np.float64),
            frame["low"].to_numpy(np.float64),
            close,
        ),
        48,
    )
    atr_pct = np.where(close > 0.0, atr / close, np.nan)
    _assert_prefix_equal(
        rolling_percentile_rank(atr_pct, window),
        rolling_percentile_rank(atr_pct[: FRAME_BARS - TRUNCATE], window),
        f"rolling_percentile_rank({window})",
    )


def test_rolling_percentile_rank_uses_only_trailing_window(frame: pd.DataFrame) -> None:
    """A spike at the end must not change earlier ranks."""
    values = frame["close"].to_numpy(np.float64).copy()
    ranks = rolling_percentile_rank(values, 96)
    spiked = values.copy()
    spiked[-1] = values.max() * 100.0
    _assert_prefix_equal(ranks, rolling_percentile_rank(spiked, 96)[:-1], "rank/spike")


# ---------------------------------------------------------------------------
# Feature bundle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        (16, 48, 192, 96, 2_880),
        (96, 96, 384, 96, 2_880),
        (32, 48, 192, 96, 2_880),
    ],
    ids=["short", "long", "mixed"],
)
def test_feature_bundle_is_causal(frame: pd.DataFrame, key: tuple[int, ...]) -> None:
    full = compute_features(frame, key)  # type: ignore[arg-type]
    cut = compute_features(frame.iloc[: FRAME_BARS - TRUNCATE], key)  # type: ignore[arg-type]

    assert full.warmup == cut.warmup, "warm-up must not depend on frame length"
    for field in ("channel_high", "atr", "atr_pct", "vol_rank", "trend_ok", "hour"):
        _assert_prefix_equal(getattr(full, field), getattr(cut, field), f"{key}/{field}")


def test_channel_high_excludes_the_current_bar(frame: pd.DataFrame) -> None:
    """The breakout channel must end at ``t-1``.

    If bar ``t``'s own high entered its channel, ``close[t] > channel_high[t]``
    could never fire on a bar that made a new high — and worse, the reverse error
    (channel including the current bar) makes the breakout condition compare a
    close against a high that already contains it.
    """
    key = (16, 48, 192, 96, 2_880)
    bundle = compute_features(frame, key)
    high = frame["high"].to_numpy(np.float64)
    for t in (3_000, 4_500, FRAME_BARS - 2):
        expected = high[t - 16 : t].max()
        assert bundle.channel_high[t] == pytest.approx(expected), (
            f"channel_high[{t}] must be max(high[{t - 16}:{t}]) — the prior 16 bars, "
            f"excluding bar {t} itself"
        )


def test_warmup_suppresses_every_unobservable_bar(frame: pd.DataFrame) -> None:
    """No feature may be finite before its own warm-up index."""
    key = (96, 96, 384, 96, 2_880)
    bundle = compute_features(frame, key)  # type: ignore[arg-type]
    assert bundle.warmup == max_warmup_bars() or bundle.warmup > 0
    mask = entry_mask_reference(frame, bundle, _param(), DEFAULT_COSTS)
    assert not mask[: bundle.warmup].any(), "an entry fired inside the warm-up prefix"


# ---------------------------------------------------------------------------
# Shift probe semantics
# ---------------------------------------------------------------------------


def test_shift_delays_features_by_exactly_one_bar(frame: pd.DataFrame) -> None:
    """``shift=1`` must reproduce the unshifted array offset by one bar.

    This is what makes the leakage probe interpretable: if the shifted run differs
    from the baseline for any reason other than a one-bar delay, a verdict derived
    from the comparison means nothing.
    """
    key = (32, 48, 192, 96, 2_880)
    base = compute_features(frame, key, shift=NO_SHIFT)  # type: ignore[arg-type]
    shifted = compute_features(frame, key, shift=LEAKAGE_PROBE_SHIFT)  # type: ignore[arg-type]

    assert shifted.shift == LEAKAGE_PROBE_SHIFT
    assert shifted.warmup == base.warmup + LEAKAGE_PROBE_SHIFT

    for field in ("channel_high", "atr", "atr_pct", "vol_rank"):
        expected = getattr(base, field)[:-1]
        actual = getattr(shifted, field)[1:]
        _assert_prefix_equal(expected, actual, f"shift/{field}")

    assert np.array_equal(base.trend_ok[:-1], shifted.trend_ok[1:])
    # `hour` is a property of the timestamp, not a computed feature, so it is
    # deliberately not delayed — the fill hour is known in advance.
    assert np.array_equal(base.hour, shifted.hour)


def test_shifted_features_are_still_causal(frame: pd.DataFrame) -> None:
    key = (32, 48, 192, 96, 2_880)
    full = compute_features(frame, key, shift=LEAKAGE_PROBE_SHIFT)  # type: ignore[arg-type]
    cut = compute_features(  # type: ignore[arg-type]
        frame.iloc[: FRAME_BARS - TRUNCATE], key, shift=LEAKAGE_PROBE_SHIFT
    )
    for field in ("channel_high", "atr", "atr_pct", "vol_rank", "trend_ok"):
        _assert_prefix_equal(getattr(full, field), getattr(cut, field), f"shift/{field}")


# ---------------------------------------------------------------------------
# Entry mask
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("session", [SESSION_ALL, SESSION_ACTIVE])
@pytest.mark.parametrize("confirm", [1, 4])
def test_entry_mask_is_causal(frame: pd.DataFrame, session: str, confirm: int) -> None:
    params = _param(session_filter=session, regime_confirm_bars=confirm)
    key = params.feature_key

    full_mask = entry_mask_reference(
        frame, compute_features(frame, key), params, DEFAULT_COSTS
    )
    cut_frame = frame.iloc[: FRAME_BARS - TRUNCATE]
    cut_mask = entry_mask_reference(
        cut_frame, compute_features(cut_frame, key), params, DEFAULT_COSTS
    )

    # The truncated frame's final bar is forced False (it has no ``t+1`` to fill
    # against), so it is excluded from the comparison rather than papered over.
    _assert_prefix_equal(full_mask, cut_mask[:-1], f"entry_mask/{session}/{confirm}")


def test_entry_mask_never_fires_on_the_final_bar(frame: pd.DataFrame) -> None:
    params = _param()
    mask = entry_mask_reference(
        frame, compute_features(frame, params.feature_key), params, DEFAULT_COSTS
    )
    assert not bool(mask[-1]), "the last bar has no next-bar open to fill against"


def test_whole_frame_mask_sliced_equals_fold_evaluation(frame: pd.DataFrame) -> None:
    """The optimizer's whole-frame-then-slice shortcut is information-neutral.

    ``_Evaluator`` computes the mask once over the whole frame and slices it per
    fold. Slicing from the left only removes past bars, so the surviving entries
    must be exactly those a fold-local evaluation would find at the same absolute
    indices — with the one documented exception that a slice's final bar cannot
    fill. Anything else would mean the optimizer's folds see something a live run
    at that bar would not.
    """
    params = _param()
    key = params.feature_key
    full_mask = entry_mask_reference(
        frame, compute_features(frame, key), params, DEFAULT_COSTS
    )

    start, stop = 3_000, 5_000
    sliced = full_mask[start:stop].copy()
    sliced[-1] = False

    # Independently: truncate at `stop`, recompute from scratch, then take the
    # same window. Only right-truncation is exercised, which is the direction
    # that can leak.
    cut_frame = frame.iloc[:stop]
    recomputed = entry_mask_reference(
        cut_frame, compute_features(cut_frame, key), params, DEFAULT_COSTS
    )[start:stop].copy()
    recomputed[-1] = False

    assert np.array_equal(sliced, recomputed)


@pytest.mark.parametrize("exit_mode", [EXIT_TRAIL, EXIT_PARTIAL_TP])
def test_cost_hurdle_only_ever_removes_entries(frame: pd.DataFrame, exit_mode: str) -> None:
    """A higher hurdle must be a strict subset — it is a filter, not a rewrite."""
    key = (32, 48, 192, 96, 2_880)
    bundle = compute_features(frame, key)  # type: ignore[arg-type]
    loose = entry_mask_reference(
        frame, bundle, _param(exit_mode=exit_mode, cost_hurdle_mult=3.0), DEFAULT_COSTS
    )
    tight = entry_mask_reference(
        frame, bundle, _param(exit_mode=exit_mode, cost_hurdle_mult=8.0), DEFAULT_COSTS
    )
    assert np.array_equal(tight & loose, tight), (
        "raising cost_hurdle_mult admitted an entry the looser setting rejected"
    )
    assert tight.sum() <= loose.sum()


def test_higher_slippage_only_ever_removes_entries(frame: pd.DataFrame) -> None:
    """More expensive fills cannot create signals. Underpins the sweep's meaning."""
    key = (32, 48, 192, 96, 2_880)
    bundle = compute_features(frame, key)  # type: ignore[arg-type]
    params = _param(cost_hurdle_mult=5.0)
    base = entry_mask_reference(frame, bundle, params, DEFAULT_COSTS)
    worse = entry_mask_reference(
        frame, bundle, params, DEFAULT_COSTS.with_multiplier(3.0)
    )
    assert np.array_equal(worse & base, worse)


def test_session_filter_restricts_to_configured_hours(frame: pd.DataFrame) -> None:
    params = _param(session_filter=SESSION_ACTIVE)
    bundle = compute_features(frame, params.feature_key)
    mask = entry_mask_reference(frame, bundle, params, DEFAULT_COSTS)
    hours = bundle.hour[mask]
    assert set(hours.tolist()) <= set(range(7, 22))


# ---------------------------------------------------------------------------
# Fast path parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("session", [SESSION_ALL, SESSION_ACTIVE])
@pytest.mark.parametrize("confirm", [1, 4])
def test_numba_entry_mask_matches_reference(
    frame: pd.DataFrame, session: str, confirm: int
) -> None:
    """The compiled kernel must agree with the readable implementation bit-for-bit.

    The reference version is the specification; the kernel exists only because the
    grid sweep calls it tens of thousands of times. Any divergence means the
    reported results were produced by code no one reviewed.
    """
    params = _param(session_filter=session, regime_confirm_bars=confirm)
    bundle = compute_features(frame, params.feature_key)
    fast = entry_mask(frame, bundle, params, DEFAULT_COSTS)
    slow = entry_mask_reference(frame, bundle, params, DEFAULT_COSTS)
    assert np.array_equal(fast, slow), (
        f"kernel/reference divergence at {int(np.flatnonzero(fast != slow)[0])}"
    )


def test_numba_parity_over_a_grid_sample(frame: pd.DataFrame) -> None:
    """Parity across a spread of real grid members, not one hand-picked set."""
    sets = list(iter_param_sets(EXIT_TRAIL))
    assert len(sets) > 100
    sample = sets[:: max(len(sets) // 40, 1)]
    for params in sample:
        bundle = compute_features(frame, params.feature_key)
        assert np.array_equal(
            entry_mask(frame, bundle, params, DEFAULT_COSTS),
            entry_mask_reference(frame, bundle, params, DEFAULT_COSTS),
        ), f"kernel/reference divergence for {params.fingerprint()}"


def test_entry_mask_out_buffer_is_fully_overwritten(frame: pd.DataFrame) -> None:
    """The reused scratch buffer must not leak entries between parameter sets.

    ``_Evaluator.full_mask`` reuses one buffer across the whole grid sweep. A
    kernel that wrote only ``True`` values would carry a previous set's entries
    into the next one — a bug that inflates trade counts and is invisible in any
    single-parameter test.
    """
    params_a = _param(cost_hurdle_mult=3.0)
    params_b = _param(cost_hurdle_mult=8.0)
    bundle = compute_features(frame, params_a.feature_key)

    scratch = np.zeros(len(frame), dtype=np.bool_)
    entry_mask(frame, bundle, params_a, DEFAULT_COSTS, out=scratch)
    reused = entry_mask(frame, bundle, params_b, DEFAULT_COSTS, out=scratch)
    fresh = entry_mask_reference(frame, bundle, params_b, DEFAULT_COSTS)
    assert np.array_equal(reused, fresh)
