"""Feature-shift contract tests — the leakage-validation probe must be exact.

Two properties matter and are asserted here:

1. ``feature_shift=0`` changes nothing. The production path must be identical to
   the pre-refactor behaviour, or the "before" half of every leakage comparison
   is meaningless.
2. ``feature_shift=n`` delays *every* derived input by exactly ``n`` bars —
   ``shifted[i] == original[i - n]`` — with no feature left un-shifted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.backtest.atr_engine import Backtester
from engine.feature_shift import (
    LEAKAGE_PROBE_SHIFT,
    NO_SHIFT,
    shift_bool_feature,
    shift_feature,
    validate_feature_shift,
)
from engine.indicators.atr import atr
from engine.optimize import (
    DonchianAtrParamSet,
    run_atr_backtest,
    walk_forward_optimize,
)
from engine.regime_filter import (
    apply_regime_thresholds,
    compute_regime_components,
    compute_regime_mask,
)
from engine.strategies.donchian_atr import DonchianAtrStrategy
from tests.conftest import make_ohlcv


@pytest.fixture
def df() -> pd.DataFrame:
    return make_ohlcv(600, seed=7)


# ---------------------------------------------------------------------------
# shift primitives
# ---------------------------------------------------------------------------


def test_shift_feature_zero_is_identity() -> None:
    s = pd.Series([1.0, 2.0, 3.0])
    assert shift_feature(s, NO_SHIFT) is s


def test_shift_feature_delays_by_n() -> None:
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    out = shift_feature(s, 1)
    assert pd.isna(out.iloc[0])
    assert out.iloc[1] == 1.0
    assert out.iloc[3] == 3.0


def test_shift_bool_feature_fills_gap_with_false() -> None:
    s = pd.Series([True, True, False, True])
    out = shift_bool_feature(s, 1)
    assert out.dtype == bool
    assert out.tolist() == [False, True, True, False]


def test_shift_bool_feature_zero_is_identity() -> None:
    s = pd.Series([True, False])
    assert shift_bool_feature(s, NO_SHIFT) is s


@pytest.mark.parametrize("bad", [-1, -5])
def test_validate_feature_shift_rejects_negative(bad: int) -> None:
    with pytest.raises(ValueError, match="must be >= 0"):
        validate_feature_shift(bad)


def test_leakage_probe_shift_is_one_candle() -> None:
    """The probe the report is built on must be exactly one bar."""
    assert LEAKAGE_PROBE_SHIFT == 1
    assert NO_SHIFT == 0


# ---------------------------------------------------------------------------
# regime components: ADX, EMA direction, ATR percentile
# ---------------------------------------------------------------------------


def test_regime_components_shift_matches_manual_shift(df: pd.DataFrame) -> None:
    base = compute_regime_components(df)
    shifted = compute_regime_components(df, feature_shift=1)

    pd.testing.assert_series_equal(
        shifted.adx, base.adx.shift(1), check_names=False
    )
    pd.testing.assert_series_equal(
        shifted.atr_pct_rank, base.atr_pct_rank.shift(1), check_names=False
    )
    expected_ema = base.above_ema.shift(1).fillna(False).astype(bool)
    pd.testing.assert_series_equal(
        shifted.above_ema, expected_ema, check_names=False
    )


def test_regime_components_default_is_unshifted(df: pd.DataFrame) -> None:
    base = compute_regime_components(df)
    explicit = compute_regime_components(df, feature_shift=NO_SHIFT)
    pd.testing.assert_series_equal(base.adx, explicit.adx)
    pd.testing.assert_series_equal(base.above_ema, explicit.above_ema)
    pd.testing.assert_series_equal(base.atr_pct_rank, explicit.atr_pct_rank)


def test_regime_mask_shift_equals_shifted_mask(df: pd.DataFrame) -> None:
    """Thresholds are element-wise, so the derived mask inherits the delay."""
    base_mask = compute_regime_mask(df, adx_threshold=25, vol_percentile_min=0.3)
    shifted_mask = compute_regime_mask(
        df, adx_threshold=25, vol_percentile_min=0.3, feature_shift=1
    )
    expected = base_mask.shift(1).fillna(False).astype(bool)
    pd.testing.assert_series_equal(shifted_mask, expected, check_names=False)


def test_regime_mask_shift_never_permits_more_entries(df: pd.DataFrame) -> None:
    """A delay may only remove permission on a given bar, never add it late."""
    base = compute_regime_mask(df, feature_shift=0)
    shifted = compute_regime_mask(df, feature_shift=1)
    assert int(shifted.sum()) <= int(base.sum()) + 1


def test_apply_regime_thresholds_on_shifted_components(df: pd.DataFrame) -> None:
    comps = compute_regime_components(df, feature_shift=2)
    mask = apply_regime_thresholds(comps, adx_threshold=20, vol_percentile_min=0.2)
    assert mask.dtype == bool
    assert not bool(mask.iloc[0])


# ---------------------------------------------------------------------------
# Donchian channels
# ---------------------------------------------------------------------------


def test_donchian_channels_shift_by_one(df: pd.DataFrame) -> None:
    base = DonchianAtrStrategy(donchian_period=20, use_regime_filter=False)
    shifted = DonchianAtrStrategy(
        donchian_period=20, use_regime_filter=False, feature_shift=1
    )
    b_upper, b_lower = base.donchian_channels(df)
    s_upper, s_lower = shifted.donchian_channels(df)
    pd.testing.assert_series_equal(s_upper, b_upper.shift(1), check_names=False)
    pd.testing.assert_series_equal(s_lower, b_lower.shift(1), check_names=False)


def test_donchian_channels_exclude_current_bar(df: pd.DataFrame) -> None:
    """Base contract: bar i's own high never enters bar i's upper band."""
    strat = DonchianAtrStrategy(donchian_period=10, use_regime_filter=False)
    upper, _ = strat.donchian_channels(df)
    highs = df["high"].astype(float)
    for i in range(20, 40):
        expected = highs.iloc[i - 10 : i].max()
        assert upper.iloc[i] == pytest.approx(expected)


def test_donchian_shifted_channel_excludes_prior_bar_too(df: pd.DataFrame) -> None:
    strat = DonchianAtrStrategy(
        donchian_period=10, use_regime_filter=False, feature_shift=1
    )
    upper, _ = strat.donchian_channels(df)
    highs = df["high"].astype(float)
    for i in range(20, 40):
        expected = highs.iloc[i - 11 : i - 1].max()
        assert upper.iloc[i] == pytest.approx(expected)


def test_donchian_warmup_grows_with_shift() -> None:
    base = DonchianAtrStrategy(donchian_period=20, use_regime_filter=False)
    shifted = DonchianAtrStrategy(
        donchian_period=20, use_regime_filter=False, feature_shift=3
    )
    assert shifted.warmup_bars() == base.warmup_bars() + 3


def test_donchian_warmup_grows_with_shift_under_regime() -> None:
    base = DonchianAtrStrategy(donchian_period=20, use_regime_filter=True)
    shifted = DonchianAtrStrategy(
        donchian_period=20, use_regime_filter=True, feature_shift=2
    )
    assert shifted.warmup_bars() == base.warmup_bars() + 2


def test_donchian_signal_arrays_change_under_shift(df: pd.DataFrame) -> None:
    base = DonchianAtrStrategy(donchian_period=10, use_regime_filter=False)
    shifted = DonchianAtrStrategy(
        donchian_period=10, use_regime_filter=False, feature_shift=1
    )
    b_buys, _ = base.generate_signal_arrays(df)
    s_buys, _ = shifted.generate_signal_arrays(df)
    # Both must fire somewhere, and the delay must actually alter the timing.
    assert b_buys.any()
    assert not np.array_equal(b_buys, s_buys)


def test_donchian_generate_signal_agrees_with_arrays_under_shift(
    df: pd.DataFrame,
) -> None:
    """Scalar and vectorized paths must share the shifted channel."""
    strat = DonchianAtrStrategy(
        donchian_period=10, use_regime_filter=False, feature_shift=1
    )
    buys, sells = strat.generate_signal_arrays(df)
    from engine.strategies.base import Signal

    for i in (120, 200, 321, 450):
        sig = strat.generate_signal(df.iloc[: i + 1])
        if buys[i]:
            assert sig is Signal.BUY
        elif sells[i]:
            assert sig is Signal.SELL
        else:
            assert sig is Signal.HOLD


# ---------------------------------------------------------------------------
# Backtester ATR
# ---------------------------------------------------------------------------


def test_backtester_atr_series_is_shifted(df: pd.DataFrame) -> None:
    strat = DonchianAtrStrategy(donchian_period=10, use_regime_filter=False)
    base = Backtester(strat, atr_period=14)
    shifted = Backtester(strat, atr_period=14, feature_shift=1)
    expected = atr(df, 14)
    pd.testing.assert_series_equal(base.atr_series(df), expected, check_names=False)
    pd.testing.assert_series_equal(
        shifted.atr_series(df), expected.shift(1), check_names=False
    )


def test_backtester_warmup_grows_with_shift() -> None:
    strat = DonchianAtrStrategy(donchian_period=10, use_regime_filter=False)
    base = Backtester(strat, atr_period=14)
    shifted = Backtester(strat, atr_period=14, feature_shift=4)
    assert shifted._warmup() >= base._warmup() + 4


def test_backtester_rejects_negative_shift() -> None:
    strat = DonchianAtrStrategy(donchian_period=10, use_regime_filter=False)
    with pytest.raises(ValueError, match="must be >= 0"):
        Backtester(strat, feature_shift=-1)


# ---------------------------------------------------------------------------
# End-to-end: default path unchanged, shifted path different
# ---------------------------------------------------------------------------


def _params(exit_mode: str = "chandelier") -> DonchianAtrParamSet:
    return DonchianAtrParamSet(
        donchian_period=20,
        atr_period=14,
        atr_mult_sl=1.5,
        rr=2.0,
        side="long_only",
        adx_threshold=20.0,
        vol_percentile_min=0.3,
        exit_mode=exit_mode,
        atr_mult_trail=3.0,
    )


@pytest.mark.parametrize("exit_mode", ["fixed_rr", "chandelier", "partial_tp"])
def test_explicit_zero_shift_matches_default(exit_mode: str) -> None:
    """feature_shift=0 must reproduce production exactly, per exit mode."""
    frame = make_ohlcv(900, seed=11)
    params = _params(exit_mode)
    default = run_atr_backtest(frame, params, strategy="donchian_atr")
    explicit = run_atr_backtest(
        frame, params, strategy="donchian_atr", feature_shift=NO_SHIFT
    )
    assert default.total_trades == explicit.total_trades
    assert default.equity_curve == explicit.equity_curve
    assert default.profit_factor == explicit.profit_factor
    assert default.expectancy_r == explicit.expectancy_r


@pytest.mark.parametrize("exit_mode", ["fixed_rr", "chandelier", "partial_tp"])
def test_shifted_backtest_differs_from_baseline(exit_mode: str) -> None:
    frame = make_ohlcv(900, seed=11)
    params = _params(exit_mode)
    base = run_atr_backtest(frame, params, strategy="donchian_atr")
    shifted = run_atr_backtest(
        frame, params, strategy="donchian_atr", feature_shift=1
    )
    # A one-bar delay must move something; identical results would mean the
    # shift never reached the engine.
    assert (base.total_trades, base.equity_curve[-1]) != (
        shifted.total_trades,
        shifted.equity_curve[-1],
    )


def test_run_atr_backtest_rejects_negative_shift() -> None:
    frame = make_ohlcv(300, seed=3)
    with pytest.raises(ValueError, match="must be >= 0"):
        run_atr_backtest(
            frame, _params(), strategy="donchian_atr", feature_shift=-1
        )


def test_walk_forward_optimize_threads_shift() -> None:
    """The WFO entry point must accept and propagate the shift end to end."""
    frame = make_ohlcv(1200, seed=5)
    grid = {
        "donchian_period": [20],
        "atr_period": [14],
        "atr_mult_sl": [1.5],
        "rr": [2.0],
        "side": ["long_only"],
        "adx_threshold": [20.0],
        "vol_percentile_min": [0.3],
        "exit_mode": ["chandelier"],
        "atr_mult_trail": [3.0],
    }
    common = dict(
        strategy="donchian_atr",
        grid=grid,
        n_folds=2,
        top=1,
        stage_top=5,
        min_trades=1,
        min_oos_trades=1,
        apply_robustness_filter=False,
        use_regime_filter=False,
    )
    base = walk_forward_optimize(frame, **common)
    shifted = walk_forward_optimize(frame, feature_shift=1, **common)
    assert base and shifted
    base_test = base[0].test
    shifted_test = shifted[0].test
    assert base_test is not None and shifted_test is not None
    assert (base_test.n_trades, base_test.expectancy_r) != (
        shifted_test.n_trades,
        shifted_test.expectancy_r,
    )
