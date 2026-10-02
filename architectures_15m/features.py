"""Feature computation for the 15m architecture.

Self-contained on purpose
-------------------------
This module reimplements the handful of primitives it needs (true range, Wilder
RMA, EMA with an SMA seed, trailing percentile rank) rather than importing
``engine.indicators`` or ``engine.feature_shift``. Those 4h modules are generic
enough to have been shared, but importing them would weaken the isolation proof
in ``tests/test_15m_isolation.py`` from "no ``engine`` import exists" to "the
``engine`` imports that exist were audited" — a materially weaker claim, for the
sake of about forty lines. The seed conventions match TA-Lib (and therefore the
4h implementations) so the two tracks measure the same quantities.

Causality
---------
Every feature is a trailing-only function of bars at or before its own index,
and ``rolling_percentile_rank`` in particular is a *trailing* rank, never a
whole-sample quantile — the single most common way a volatility filter leaks the
future. ``tests/test_15m_causality.py`` proves this by truncation: recomputing
each feature on ``df[:k]`` must leave the value at ``k-1`` bit-identical.

Timestamp semantics
-------------------
``timestamp`` is the candle's **close** time in UTC, matching the project-wide
convention. A feature at index ``t`` is therefore knowable at ``timestamp[t]``,
and the earliest tradeable moment is the open of bar ``t+1`` (which is the same
instant as ``timestamp[t]``). The session filter is applied to ``timestamp[t]``
because that is when the fill happens.

Leakage probe
-------------
``shift=n`` delays every *derived* feature by ``n`` bars while leaving raw OHLCV
untouched, identical to the 4h ``feature_shift`` contract. ``shift=0`` is the
production path. Warm-up is extended by ``shift`` so the extra leading NaNs can
never be consumed as signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from architectures_15m.costs import CostModel15m
from architectures_15m.params import SESSION_HOURS, ParamSet15m

#: Production default — no delay, no behaviour change.
NO_SHIFT = 0

#: The delay used by the leakage probe: exactly one candle.
LEAKAGE_PROBE_SHIFT = 1

REQUIRED_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """True range. Index 0 is NaN — it has no previous close."""
    prev_close = np.empty_like(close)
    prev_close[0] = np.nan
    prev_close[1:] = close[:-1]
    a = high - low
    b = np.abs(high - prev_close)
    c = np.abs(low - prev_close)
    return np.fmax(a, np.fmax(b, c))


def wilder_rma(values: np.ndarray, period: int, *, data_start: int = 1) -> np.ndarray:
    """Wilder's smoothing with TA-Lib seed semantics.

    Seeded at ``data_start + period - 1`` with the mean of
    ``values[data_start : data_start + period]``, then
    ``rma[i] = rma[i-1] + (x[i] - rma[i-1]) / period``. Leading positions are
    NaN. Matches ``engine.indicators.base.wilder_smooth_vectorized``.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    seed_idx = data_start + period - 1
    if n <= seed_idx:
        return out
    window = values[data_start : data_start + period]
    if window.shape[0] < period or not np.all(np.isfinite(window)):
        return out
    alpha = 1.0 / period
    prev = float(window.mean())
    out[seed_idx] = prev
    for i in range(seed_idx + 1, n):
        x = values[i]
        if not np.isfinite(x):
            out[i] = np.nan
            prev = np.nan
            continue
        if not np.isfinite(prev):
            prev = x
        else:
            prev = prev + (x - prev) * alpha
        out[i] = prev
    return out


def ema_sma_seed(values: np.ndarray, period: int) -> np.ndarray:
    """EMA seeded with the SMA of the first ``period`` values.

    First valid index is ``period - 1``. Matches the seeding convention in
    ``engine.indicators.ma``.
    """
    if period < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return out
    seed_idx = period - 1
    tail = values[seed_idx:].astype(np.float64, copy=True)
    tail[0] = float(values[:period].mean())
    out[seed_idx:] = pd.Series(tail).ewm(span=period, adjust=False).mean().to_numpy()
    return out


@njit(cache=True)
def _rolling_rank_kernel(
    codes: np.ndarray,
    valid: np.ndarray,
    window: int,
    n_codes: int,
) -> np.ndarray:
    """Trailing percentile rank via a Fenwick tree over rank-compressed values.

    ``rank[t]`` is the fraction of the ``window`` values ending at ``t`` (that
    window inclusive of ``t``) that are less than or equal to ``values[t]``.
    Only fully populated windows produce a value; anything else stays NaN. O(n
    log n) rather than the O(n * window) a rolling ``apply`` would cost, which
    is the difference between two seconds and an hour at 140k bars.
    """
    n = codes.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    tree = np.zeros(n_codes + 1, dtype=np.int64)
    live = 0
    for t in range(n):
        if valid[t]:
            idx = codes[t] + 1
            while idx <= n_codes:
                tree[idx] += 1
                idx += idx & (-idx)
            live += 1
        drop = t - window
        if drop >= 0 and valid[drop]:
            idx = codes[drop] + 1
            while idx <= n_codes:
                tree[idx] -= 1
                idx += idx & (-idx)
            live -= 1
        if t + 1 < window or live < window or not valid[t]:
            continue
        idx = codes[t] + 1
        total = 0
        while idx > 0:
            total += tree[idx]
            idx -= idx & (-idx)
        out[t] = total / window
    return out


def rolling_percentile_rank(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing percentile rank of ``values`` within the last ``window`` bars.

    Trailing, never global: the value at ``t`` is ranked only against bars
    ``t-window+1 .. t``. A global ``quantile`` here would let a 2024 volatility
    regime decide whether a 2021 bar was "high volatility", which is exactly the
    leak the shift probe is meant to catch.
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    arr = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(arr)
    codes = np.zeros(arr.shape[0], dtype=np.int64)
    n_codes = 1
    if valid.any():
        finite = arr[valid]
        order = np.argsort(finite, kind="mergesort")
        ranks = np.empty(finite.shape[0], dtype=np.int64)
        ranks[order] = np.arange(finite.shape[0], dtype=np.int64)
        # Ties must share a code, or the rank of a repeated value would depend
        # on its arrival order.
        sorted_vals = finite[order]
        tie_group = np.zeros(finite.shape[0], dtype=np.int64)
        if finite.shape[0] > 0:
            new_group = np.empty(finite.shape[0], dtype=bool)
            new_group[0] = True
            new_group[1:] = sorted_vals[1:] != sorted_vals[:-1]
            tie_group[order] = np.cumsum(new_group) - 1
            n_codes = int(tie_group.max()) + 1
        codes[valid] = tie_group
    return _rolling_rank_kernel(codes, valid, int(window), int(n_codes))


@njit(cache=True)
def _run_length(mask: np.ndarray) -> np.ndarray:
    """Number of consecutive ``True`` values ending at each index."""
    n = mask.shape[0]
    out = np.zeros(n, dtype=np.int32)
    run = 0
    for i in range(n):
        run = run + 1 if mask[i] else 0
        out[i] = run
    return out


def _delay(values: np.ndarray, shift: int) -> np.ndarray:
    """Delay a float feature by ``shift`` bars, NaN-filling the leading gap."""
    if shift == 0:
        return values
    out = np.full_like(values, np.nan)
    out[shift:] = values[:-shift]
    return out


def _delay_bool(values: np.ndarray, shift: int) -> np.ndarray:
    """Delay a boolean feature. An unknown gate reads as "not permitted"."""
    if shift == 0:
        return values
    out = np.zeros_like(values, dtype=bool)
    out[shift:] = values[:-shift]
    return out


# ---------------------------------------------------------------------------
# Feature bundle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureBundle15m:
    """Derived arrays shared by every parameter set with the same lookbacks.

    Only the five lookbacks live in ``ParamSet15m.feature_key``; the scalar
    thresholds (volatility band, ATR multiples, cost hurdle, session,
    confirmation) are applied downstream in :func:`entry_mask`. That is what
    makes a five-figure grid affordable: the eight rolling computations over
    140k bars happen once per key, not once per parameter set.
    """

    channel_high: np.ndarray
    atr: np.ndarray
    atr_pct: np.ndarray
    vol_rank: np.ndarray
    trend_ok: np.ndarray
    hour: np.ndarray
    warmup: int
    shift: int

    def __len__(self) -> int:
        return self.atr.shape[0]


def validate_frame(df: pd.DataFrame) -> None:
    """Reject a frame that cannot be used, before any expensive work."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"frame is missing required columns: {missing}")
    if len(df) == 0:
        raise ValueError("frame is empty")
    timestamps = pd.to_datetime(df["timestamp"], utc=True)
    if not timestamps.is_monotonic_increasing:
        raise ValueError("timestamp column must be sorted ascending")
    if timestamps.duplicated().any():
        raise ValueError("timestamp column contains duplicates")


def compute_features(
    df: pd.DataFrame,
    key: tuple[int, int, int, int, int],
    *,
    shift: int = NO_SHIFT,
) -> FeatureBundle15m:
    """Compute the derived arrays for one ``feature_key``.

    Parameters
    ----------
    key:
        ``(breakout_lookback, atr_lookback, trend_ema_bars, trend_slope_bars,
        vol_rank_window)`` — i.e. ``ParamSet15m.feature_key``.
    shift:
        Leakage-probe delay in bars. 0 is the production path.
    """
    if shift < 0:
        raise ValueError(f"shift must be >= 0, got {shift}")
    breakout_lookback, atr_lookback, trend_ema_bars, trend_slope_bars, vol_window = key

    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)

    # Breakout channel: max of the *prior* `breakout_lookback` highs. The
    # rolling max ends at t-1, so bar t's own high can never trigger bar t.
    channel_high = (
        pd.Series(high).rolling(breakout_lookback, min_periods=breakout_lookback).max().shift(1)
    ).to_numpy(dtype=np.float64)

    atr = wilder_rma(true_range(high, low, close), atr_lookback)
    with np.errstate(divide="ignore", invalid="ignore"):
        atr_pct = np.where(close > 0.0, atr / close, np.nan)

    vol_rank = rolling_percentile_rank(atr_pct, vol_window)

    trend_ema = ema_sma_seed(close, trend_ema_bars)
    prior_ema = np.full_like(trend_ema, np.nan)
    if trend_slope_bars < trend_ema.shape[0]:
        prior_ema[trend_slope_bars:] = trend_ema[:-trend_slope_bars]
    with np.errstate(invalid="ignore"):
        trend_ok = (close > trend_ema) & (trend_ema > prior_ema)
    trend_ok = np.where(np.isfinite(trend_ema) & np.isfinite(prior_ema), trend_ok, False)

    timestamps = pd.to_datetime(df["timestamp"], utc=True)
    hour = timestamps.dt.hour.to_numpy(dtype=np.int64)

    # First index at which each feature is genuinely observable.
    warmup = max(
        breakout_lookback,
        atr_lookback,
        atr_lookback + vol_window - 1,
        trend_ema_bars - 1 + trend_slope_bars,
    )

    return FeatureBundle15m(
        channel_high=_delay(channel_high, shift),
        atr=_delay(atr, shift),
        atr_pct=_delay(atr_pct, shift),
        vol_rank=_delay(vol_rank, shift),
        trend_ok=_delay_bool(np.asarray(trend_ok, dtype=bool), shift),
        hour=hour,
        warmup=warmup + shift,
        shift=shift,
    )


class FeatureCache15m:
    """Memoizes :func:`compute_features` per ``(feature_key, shift)`` per frame.

    Keyed by the frame's identity *and* its length so a differently sliced fold
    can never be served a parent frame's arrays.
    """

    def __init__(self) -> None:
        self._store: dict[tuple[int, int, tuple[int, ...], int], FeatureBundle15m] = {}

    def get(
        self,
        df: pd.DataFrame,
        key: tuple[int, int, int, int, int],
        *,
        shift: int = NO_SHIFT,
    ) -> FeatureBundle15m:
        cache_key = (id(df), len(df), tuple(key), int(shift))
        bundle = self._store.get(cache_key)
        if bundle is None:
            bundle = compute_features(df, key, shift=shift)
            self._store[cache_key] = bundle
        return bundle

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


# ---------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------


@njit(cache=True)
def _entry_mask_kernel(
    close: np.ndarray,
    channel_high: np.ndarray,
    atr: np.ndarray,
    atr_pct: np.ndarray,
    vol_rank: np.ndarray,
    trend_ok: np.ndarray,
    hour: np.ndarray,
    allowed_hours: np.ndarray,
    vol_rank_min: float,
    vol_rank_max: float,
    atr_mult_sl: float,
    cost_hurdle_mult: float,
    regime_confirm_bars: int,
    fee_pct: float,
    base_slip: float,
    slip_atr_frac: float,
    slip_mult: float,
    warmup: int,
    out: np.ndarray,
) -> None:
    """Single-pass entry mask. Semantics identical to :func:`entry_mask_reference`.

    The reference implementation below is the readable specification; this is the
    hot path, because the WFO evaluates it once per parameter set and the grid has
    five figures of them. ``tests/test_15m_signal.py`` asserts the two agree
    bit-for-bit on real bars — that equality is the reason it is safe to keep a
    fast duplicate of the rule at all.
    """
    n = close.shape[0]
    run = 0
    for i in range(n):
        out[i] = False

        ch = channel_high[i]
        a = atr[i]
        ap = atr_pct[i]
        vr = vol_rank[i]

        finite = (
            ch == ch
            and a == a
            and ap == ap
            and vr == vr
            and a > 0.0
        )
        if not finite:
            run = 0
            continue

        in_band = vol_rank_min <= vr <= vol_rank_max
        if trend_ok[i] and in_band:
            run += 1
        else:
            run = 0

        if i < warmup or i >= n - 1:
            continue
        if run < regime_confirm_bars:
            continue
        if not allowed_hours[hour[i]]:
            continue
        if not (close[i] > ch):
            continue

        risk_frac = atr_mult_sl * ap
        slippage = (base_slip + slip_atr_frac * ap) * slip_mult
        round_trip = 2.0 * (fee_pct + slippage)
        if risk_frac < cost_hurdle_mult * round_trip:
            continue

        out[i] = True


def entry_mask(
    df: pd.DataFrame,
    bundle: FeatureBundle15m,
    params: ParamSet15m,
    costs: CostModel15m,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Bars whose close constitutes a valid entry decision (fast path)."""
    close = df["close"].to_numpy(dtype=np.float64)
    n = close.shape[0]
    if len(bundle) != n:
        raise ValueError(f"feature bundle length {len(bundle)} != frame length {n}")

    if out is None or out.shape[0] != n:
        out = np.zeros(n, dtype=np.bool_)

    allowed_hours = np.zeros(24, dtype=np.bool_)
    for hour_value in SESSION_HOURS[params.session_filter]:
        allowed_hours[hour_value] = True

    _entry_mask_kernel(
        close,
        bundle.channel_high,
        bundle.atr,
        bundle.atr_pct,
        bundle.vol_rank,
        np.ascontiguousarray(bundle.trend_ok, dtype=np.bool_),
        np.ascontiguousarray(bundle.hour, dtype=np.int64),
        allowed_hours,
        float(params.vol_rank_min),
        float(params.vol_rank_max),
        float(params.atr_mult_sl),
        float(params.cost_hurdle_mult),
        int(params.regime_confirm_bars),
        float(costs.fee_pct),
        float(costs.base_slippage_pct),
        float(costs.slippage_atr_frac),
        float(costs.slippage_multiplier),
        int(bundle.warmup),
        out,
    )
    return out


def entry_mask_reference(
    df: pd.DataFrame,
    bundle: FeatureBundle15m,
    params: ParamSet15m,
    costs: CostModel15m,
) -> np.ndarray:
    """Bars whose close constitutes a valid entry decision.

    A ``True`` at index ``t`` means "decide at ``timestamp[t]``, fill at the
    open of bar ``t+1``". The five conditions:

    1. **Breakout** — raw ``close[t]`` exceeds the prior-bar channel. Raw price
       is intentionally not delayed by the probe; only the channel is.
    2. **Regime** — trend flag true and ATR% rank inside the band, held for
       ``regime_confirm_bars`` consecutive bars.
    3. **Session** — the fill hour is inside the configured window.
    4. **Cost hurdle** — the stop distance (the R unit) is at least
       ``cost_hurdle_mult`` times round-trip cost. Without this a 15m system
       happily takes trades whose entire theoretical edge is smaller than its
       fees, and the optimizer will find them because they raise win rate.
    5. **Observability** — past warm-up, and every input finite.
    """
    close = df["close"].to_numpy(dtype=np.float64)
    n = close.shape[0]
    if len(bundle) != n:
        raise ValueError(f"feature bundle length {len(bundle)} != frame length {n}")

    finite = (
        np.isfinite(bundle.channel_high)
        & np.isfinite(bundle.atr)
        & np.isfinite(bundle.atr_pct)
        & np.isfinite(bundle.vol_rank)
        & (bundle.atr > 0.0)
    )

    with np.errstate(invalid="ignore"):
        breakout = close > bundle.channel_high
        in_band = (bundle.vol_rank >= params.vol_rank_min) & (
            bundle.vol_rank <= params.vol_rank_max
        )
    breakout = np.where(finite, breakout, False)
    in_band = np.where(finite, in_band, False)

    regime_raw = np.asarray(bundle.trend_ok & in_band, dtype=bool)
    if params.regime_confirm_bars <= 1:
        regime_ok = regime_raw
    else:
        regime_ok = _run_length(regime_raw) >= params.regime_confirm_bars

    allowed_hours = np.zeros(24, dtype=bool)
    for hour_value in SESSION_HOURS[params.session_filter]:
        allowed_hours[hour_value] = True
    session_ok = allowed_hours[bundle.hour]

    # Stop distance and round-trip cost, both as fractions of price.
    risk_frac = params.atr_mult_sl * np.where(finite, bundle.atr_pct, np.nan)
    slippage = (
        costs.base_slippage_pct + costs.slippage_atr_frac * np.where(finite, bundle.atr_pct, 0.0)
    ) * costs.slippage_multiplier
    round_trip = 2.0 * (costs.fee_pct + slippage)
    with np.errstate(invalid="ignore"):
        cost_ok = risk_frac >= params.cost_hurdle_mult * round_trip
    cost_ok = np.where(np.isfinite(risk_frac), cost_ok, False)

    observable = np.zeros(n, dtype=bool)
    if bundle.warmup < n:
        observable[bundle.warmup :] = True
    # The last bar can be decided on but never filled — there is no t+1.
    observable[n - 1] = False

    return np.asarray(
        breakout & regime_ok & session_ok & cost_ok & finite & observable,
        dtype=bool,
    )


__all__ = [
    "LEAKAGE_PROBE_SHIFT",
    "NO_SHIFT",
    "REQUIRED_COLUMNS",
    "FeatureBundle15m",
    "FeatureCache15m",
    "compute_features",
    "ema_sma_seed",
    "entry_mask",
    "entry_mask_reference",
    "rolling_percentile_rank",
    "true_range",
    "validate_frame",
    "wilder_rma",
]
